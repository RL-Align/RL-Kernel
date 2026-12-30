# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for the FLUX.3 Klein timestep vector (RFC #1477 row 05).

The reference is the trainer model of Miles 300da2ae (Apache-2.0),
``miles/backends/fsdp_utils/models/native/flux3_image/modeling.py``: its feature function is
copied below, and its MLP is computed in FP64 with the same rounding points. Set ``FLUX3_MILES``
to that file to compare with the file itself as well.
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.wan_token_linear import gemm, wan_token_linear
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.flux3_klein import timestep_condition as module
from rl_engine.models.flux3_klein.timestep_condition import timestep_condition, timestep_values
from rl_engine.ops.embedding.bf16_timestep_mlp import bf16_timestep_mlp

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
on_devices = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])

BF16, FP32 = torch.bfloat16, torch.float32
WIDTH = 3072
MAX_CHANGED = 0.01  # RFC #1477, section 3
CONTRACT = load_contract()
MILES_SHA256 = "57b4766dddeca3513f1174837cd3c9fd1207c7c219e962c808a848c9b0b412d0"

# FP32 sigmas of 10-step schedules and the value that Miles multiplies with the frequencies.
# Powers of two and zero are no use here: their product is exact, with or without a rounding.
SIGMAS = (
    (0.888888955116272, 892.0),
    (0.9230769872665405, 920.0),
    (0.8181818127632141, 816.0),
    (0.46153849363327026, 460.0),
    (0.27272728085517883, 274.0),
)
EIGHT_SIGMAS = (1.0, 5 / 7, 0.0, *(sigma for sigma, _ in SIGMAS))
WRONG_VALUES = {
    "FP32 sigma, no rounding": lambda sigma: 1000.0 * sigma,
    "FP32 sigma, product rounded": lambda sigma: (1000.0 * sigma).to(BF16).float(),
    "BF16 sigma, product not rounded": lambda sigma: 1000.0 * sigma.to(BF16).float(),
}


# References
def _miles_timestep_embedding(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
    """Copy of ``timestep_embedding``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = (1000.0 * t)[..., None].float() * freqs
    return torch.cat((torch.cos(args), torch.sin(args)), dim=-1)


def _pinned(name: str):
    """Return one definition of the file in ``FLUX3_MILES``, or None without the variable."""
    path = os.environ.get("FLUX3_MILES")
    if not path:
        return None
    source = Path(path).read_bytes()
    assert hashlib.sha256(source).hexdigest() == MILES_SHA256, "not the pinned Miles file"
    nodes = [n for n in ast.parse(source).body if getattr(n, "name", None) == name]
    assert len(nodes) == 1
    scope = {"math": math, "torch": torch, "nn": torch.nn}
    # The file imports its attention backends, so only this definition is run.
    code = compile(ast.Module(nodes, []), path, "exec", flags=annotations.compiler_flag)
    exec(code, scope)
    return scope[name]


def _features_of(values: torch.Tensor, table: torch.Tensor | None = None) -> torch.Tensor:
    """FP32 features of the numbers that multiply the frequencies, for the wrong variants."""
    if table is None:
        table = _table(values.device)
    angles = values[..., None] * table
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def _table(device) -> torch.Tensor:
    return torch.exp(-math.log(10000) * torch.arange(128, device=device, dtype=FP32) / 128)


def _round_bf16(x: torch.Tensor) -> torch.Tensor:
    """Round finite FP64 values once to the BF16 grid, ties to even. The result stays FP64."""
    assert x.dtype == torch.float64 and torch.isfinite(x).all()
    exponent = torch.frexp(x).exponent.long().clamp(min=-125) - 8
    unit = ((exponent + 1023) << 52).view(torch.float64)
    return torch.round(x / unit) * unit


def _silu(x: torch.Tensor) -> torch.Tensor:
    return x / (1 + torch.exp(-x))


def _silu_derivative(x: torch.Tensor) -> torch.Tensor:
    gate = 1 / (1 + torch.exp(-x))
    return gate + x * gate / (1 + torch.exp(x))


# Checks
def _ratio(
    actual, reference, op_class="reduction", judgment="forward_accuracy", factor=1.0, scale=1.0
) -> float:
    """Largest error divided by the WS1 limit of its element; a NaN or Inf gives infinity.

    ``factor`` makes the value wrong on purpose. ``scale`` multiplies both sides.
    """
    assert actual.shape == reference.shape and torch.isfinite(reference).all()
    tier = resolve_tolerance(CONTRACT, judgment=judgment, op_class=op_class, dtype=actual.dtype)
    expected = reference.double() * scale
    error = (actual.double() * factor * scale - expected).abs()
    error = error / (tier.atol + tier.rtol * expected.abs())
    return error.nan_to_num(nan=math.inf, posinf=math.inf).max().item()


def _assert_tier(name, actual, reference, op_class="reduction", judgment="forward_accuracy"):
    """The value meets its tier at reference RMS 1; zeros, half, 10 % more and NaN do not."""
    rms = reference.double().square().mean().sqrt().item()
    assert 0 < rms < math.inf
    ratios = {
        factor: _ratio(actual, reference, op_class, judgment, factor, 1 / rms)
        for factor in (1.0, 0.0, 0.5, 1.1, math.nan)
    }
    print(f"{name}: RMS {rms:.3f}, x by factor", {k: float(f"{v:.4g}") for k, v in ratios.items()})
    assert ratios.pop(1.0) <= 1, name
    for factor, ratio in ratios.items():
        assert ratio > 1, f"{name} times {factor} is accepted"


def _changed(actual, reference) -> torch.Tensor:
    """Share of each row's BF16 elements that differ from the FP64 reference after rounding."""
    assert actual.dtype == BF16 and actual.shape == reference.shape
    assert torch.isfinite(actual).all()
    return (actual.double() != _round_bf16(reference)).double().mean(-1)


def _differing(actual, expected) -> int:
    """Number of elements with other bits. Both sides must be finite."""
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    kind = {2: torch.int16, 4: torch.int32}[actual.element_size()]
    bits = [t.detach().contiguous().view(kind) for t in (actual, expected)]
    return int((bits[0] != bits[1]).sum())


# Inputs and runs
def _sigma(values, device="cuda") -> torch.Tensor:
    return torch.tensor(values, dtype=FP32, device=device)


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)  # on the CPU: the same inputs on every GPU model


def _normal(gen, *shape, scale=1.0) -> torch.Tensor:
    return (torch.randn(*shape, generator=gen) * scale).to(BF16).cuda()


def _weights(gen) -> tuple[torch.Tensor, torch.Tensor]:
    """Weights that give both linear layers an output RMS near 1."""
    weight_in = _normal(gen, WIDTH, 256, scale=(2 / 256) ** 0.5)
    return weight_in, _normal(gen, WIDTH, WIDTH, scale=(2.8 / WIDTH) ** 0.5)


def _capture(monkeypatch, sigma) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``timestep_condition``; return its FP32 features and what its MLP receives."""
    seen = []
    features = module.timestep_features

    def record(*args, **kwargs):
        seen.append(features(*args, **kwargs))
        return seen[-1]

    with monkeypatch.context() as patch:
        patch.setattr(module, "timestep_features", record)
        patch.setattr(module, "bf16_timestep_mlp", lambda features, *weights: features)
        received = timestep_condition(sigma, None, None)
    assert len(seen) == 1
    return seen[0], received


def _steps(features, weight_in, weight_out, grad) -> dict[str, torch.Tensor]:
    """The MLP as single operations, with every value and gradient between them."""
    leaves = [t.detach().requires_grad_() for t in (features, weight_in, weight_out)]
    linear = wan_token_linear(leaves[0], leaves[1])
    activated = F.silu(linear)
    output = wan_token_linear(activated, leaves[2])
    linear.retain_grad()
    activated.retain_grad()
    output.backward(grad)
    return {
        "linear": linear.detach(),
        "activated": activated.detach(),
        "output": output.detach(),
        "into the second layer": activated.grad,
        "through the SiLU": linear.grad,
        "features": leaves[0].grad,
        "weight_in": leaves[1].grad,
        "weight_out": leaves[2].grad,
    }


def _run(sigma, weight_in, weight_out, grad) -> dict[str, torch.Tensor]:
    leaves = [t.detach().requires_grad_() for t in (weight_in, weight_out)]
    output = timestep_condition(sigma, *leaves)
    output.backward(grad)
    return {"output": output.detach(), "weight_in": leaves[0].grad, "weight_out": leaves[1].grad}


# The checks themselves
def test_checks_reject_wrong_values() -> None:
    grid = torch.arange(0x7F80, dtype=torch.int32).to(torch.int16).view(BF16).double()
    low, high = grid[:-1], grid[1:]
    middle, step = (low + high) / 2, (high - low) * 2.0**-30
    even = torch.where(torch.arange(low.numel()) % 2 == 0, low, high)
    for x, expected in ((grid, grid), (middle, even), (middle - step, low), (middle + step, high)):
        for sign in (1, -1):
            assert torch.equal(_round_bf16(sign * x), sign * expected)

    reference = torch.randn(8, WIDTH, dtype=torch.float64, generator=_generator(1))
    good = _round_bf16(reference).to(BF16)
    _assert_tier("rounded reference", good, reference)
    assert _differing(good, good.clone()) == 0 and not _changed(good, reference).any()
    for factor in (0.0, 0.5, 1.1):
        assert _ratio(good * factor, reference) > 1
        assert (_changed(good * factor, reference) > MAX_CHANGED).all()
    for value in (math.nan, math.inf):
        bad, bad_reference = good.clone(), reference.clone()
        bad[-1, -1] = bad_reference[-1, -1] = value
        assert _ratio(bad, reference) == math.inf
        with pytest.raises(AssertionError):
            _assert_tier("one bad value", bad, reference)
        for actual in (good, bad):
            for check in (_ratio, _changed, lambda a, r: _assert_tier("", a, r)):
                with pytest.raises(AssertionError):
                    check(actual, bad_reference)
        for pair in ((bad, reference), (bad, bad_reference)):
            with pytest.raises(AssertionError):
                _changed(*pair)
        for pair in ((bad, good), (good, bad), (bad, bad)):
            with pytest.raises(AssertionError):
                _differing(*pair)
    # One unit in the last place in 31 of 3,072 elements of each row is just above 1 %.
    for count, accepted in ((30, True), (31, False)):
        moved = good.clone()
        moved.view(torch.int16)[:, :count] += 1
        assert (_changed(moved, reference).mean() <= MAX_CHANGED) == accepted
        assert _differing(moved, good) == 8 * count


# The path of sigma
@on_devices
def test_values_all_bf16_sigmas(device) -> None:
    sigma = torch.arange(0x3F80 + 1, dtype=torch.int16).view(BF16)
    assert sigma.numel() == 16257 and sigma[0] == 0 and sigma[-1] == 1
    expected = _round_bf16(sigma.double() * 1000).to(BF16)
    values = timestep_values(sigma.to(device))
    assert values.device.type == device
    assert _differing(values.cpu(), expected) == 0
    assert _differing(timestep_values(sigma.float().to(device)).cpu(), expected) == 0


@on_devices
def test_values_from_fp32(device) -> None:
    sigma = _sigma([sigma for sigma, _ in SIGMAS], device)
    contract = torch.tensor([value for _, value in SIGMAS], dtype=BF16, device=device)
    assert torch.equal(_round_bf16(_round_bf16(sigma.double()) * 1000), contract.double())
    assert _differing(timestep_values(sigma), contract) == 0
    assert _differing(timestep_values(sigma.view(5, 1)), contract.view(5, 1)) == 0
    for name, path in WRONG_VALUES.items():
        assert (path(sigma).double() != contract.double()).all(), name


@on_devices
def test_features_match_miles(device, monkeypatch) -> None:
    # At most 10 sigmas: PyTorch then computes the CPU features in one thread.
    sigma = _sigma([0.0, *(sigma for sigma, _ in SIGMAS)], device)
    expected = _miles_timestep_embedding(sigma.to(BF16))
    features, received = _capture(monkeypatch, sigma)
    assert _differing(features, expected) == 0
    assert _differing(received, expected.to(BF16)) == 0
    pinned = _pinned("timestep_embedding")
    if pinned is not None:
        assert _differing(features, pinned(sigma.to(BF16))) == 0

    def rejected(name, wrong, rows):
        assert _differing(wrong, expected) > 0, name
        ratios = [_ratio(wrong[i], expected[i], "elementwise") for i in rows]
        print(f"{device}, {name}: x {min(ratios):.4g} to {max(ratios):.4g} by row")
        for i, ratio in zip(rows, ratios):
            assert ratio > 1, (name, i)

    assert _differing(_features_of(timestep_values(sigma).float()), expected) == 0
    for name, path in WRONG_VALUES.items():
        rejected(name, _features_of(path(sigma)), range(1, 6))
    rejected("sine first", expected.roll(128, dims=-1), range(6))
    for factor in (0.0, 0.5, 1.1):
        rejected(f"times {factor}", expected * factor, range(6))
    assert _ratio(expected * math.nan, expected, "elementwise") == math.inf
    table = _table(device)
    values = timestep_values(sigma).float()
    lower = torch.nextafter(torch.nextafter(table, 0 * table), 0 * table)
    rejected("table two units lower", _features_of(values, lower), range(1, 6))
    # Whether the two devices give the same table depends on the machine.
    if device != "cpu":
        cpu_table = _table("cpu").to(device)
        other = _features_of(values, cpu_table)
        entries = _differing(table, cpu_table)
        ratios = [round(_ratio(other[i], expected[i], "elementwise"), 2) for i in range(6)]
        print(f"CPU table: {entries} of 128 frequencies differ, not asserted: x {ratios} by row")
        assert (_differing(other, expected) > 0) == (entries > 0)


@needs_cuda
@pytest.mark.parametrize("seed", range(5))
def test_wrong_values_after_the_mlp(seed: int) -> None:
    sigma, weights = _sigma([sigma for sigma, _ in SIGMAS]), _weights(_generator(100 + seed))
    output = timestep_condition(sigma, *weights)
    expected = bf16_timestep_mlp(_miles_timestep_embedding(sigma.to(BF16)).to(BF16), *weights)
    assert _differing(output, expected) == 0
    for name, path in WRONG_VALUES.items():
        wrong = bf16_timestep_mlp(_features_of(path(sigma)).to(BF16), *weights)
        ratios = [_ratio(wrong[i], output[i]) for i in range(len(SIGMAS))]
        print(f"{name}: x {min(ratios):.4g} to {max(ratios):.4g} by row")
        for i, ratio in enumerate(ratios):
            assert ratio > 1, (name, i)


# The rounding points of the MLP
@needs_cuda
@pytest.mark.parametrize("seed", range(5))
def test_rounding_points(seed: int) -> None:
    sigma, (weight_in, weight_out) = _sigma(EIGHT_SIGMAS), _weights(_generator(200 + seed))
    identity = torch.eye(WIDTH, dtype=BF16, device="cuda")
    activated = timestep_condition(sigma, weight_in, identity)
    output = timestep_condition(sigma, weight_in, weight_out)
    features = _round_bf16(_miles_timestep_embedding(sigma.to(BF16)).double())
    exact_linear = features @ weight_in.double().T
    exact_activated = _silu(_round_bf16(exact_linear))
    # The final output starts from the SiLU output of the function: one SiLU value that rounds the
    # other way shifts every output of its row, so correct code can miss 1 % over the whole chain.
    exact_output = activated.double() @ weight_out.double().T
    whole_chain = _round_bf16(exact_activated) @ weight_out.double().T
    for name, actual, exact in (
        ("SiLU output", activated, exact_activated),
        ("output from the SiLU output", output, exact_output),
    ):
        assert actual.numel() >= 10_000
        share = _changed(actual, exact).mean().item()
        print(f"{name}: {share:.4%} changed")
        assert share <= MAX_CHANGED, name
        _assert_tier(name, actual, exact)
    print(f"whole chain, not asserted: {_changed(output, whole_chain).mean().item():.4%} changed")

    first = wan_token_linear(features.to(BF16), weight_in, out_dtype=FP32)
    joined = F.silu(first).to(BF16)
    joined_output = wan_token_linear(joined, weight_out)
    not_rounded = _round_bf16(exact_activated @ weight_out.double().T).to(BF16)
    for name, wrong, exact in (
        ("joined, SiLU output", joined, exact_activated),
        ("joined, output", joined_output, exact_output),
        ("SiLU not rounded, output", not_rounded, exact_output),
    ):
        share = _changed(wrong, exact)
        print(
            f"{name}: {share.mean().item():.4%} changed, rows {share.min().item():.4%} to "
            f"{share.max().item():.4%}, tier x {_ratio(wrong, exact):.4f}"
        )
        assert (share > MAX_CHANGED).all(), name


@needs_cuda
@pytest.mark.parametrize("seed", range(5))
def test_linears_before_rounding(seed: int) -> None:
    sigma, (weight_in, weight_out) = _sigma(EIGHT_SIGMAS), _weights(_generator(300 + seed))
    identity = torch.eye(WIDTH, dtype=BF16, device="cuda")
    features = _miles_timestep_embedding(sigma.to(BF16)).to(BF16)
    activated = timestep_condition(sigma, weight_in, identity)
    first = wan_token_linear(features, weight_in, out_dtype=FP32)
    second = wan_token_linear(activated, weight_out, out_dtype=FP32)
    assert first.dtype == second.dtype == FP32
    _assert_tier("first linear, FP32", first, features.double() @ weight_in.double().T)
    _assert_tier("second linear, FP32", second, activated.double() @ weight_out.double().T)
    assert _differing(F.silu(first.to(BF16)), activated) == 0
    assert _differing(second.to(BF16), timestep_condition(sigma, weight_in, weight_out)) == 0


# Rows
@on_devices
def test_text_features(device, monkeypatch) -> None:
    features, received = _capture(monkeypatch, torch.zeros(1, device=device))
    expected = torch.tensor([[1.0] * 128 + [0.0] * 128], device=device)
    assert _differing(features, expected) == 0
    assert _differing(received, expected.to(BF16)) == 0


@needs_cuda
@pytest.mark.parametrize("seed", range(5))
def test_text_row(seed: int) -> None:
    weights = _weights(_generator(400 + seed))
    text = timestep_condition(torch.zeros(1, device="cuda"), *weights)
    images = [sigma for sigma in EIGHT_SIGMAS if sigma]
    for image in images:
        mixed = timestep_condition(_sigma([[image, 0.0], [0.0, image]]), *weights)
        assert _differing(mixed[0, 1:], text) == 0 and _differing(mixed[1, :1], text) == 0
        for wrong in (mixed[0, :1], mixed[1, 1:]):
            ratio = _ratio(wrong, text)
            assert ratio > 1, image
        print(f"image row at sigma {image:.4f} for a text token: x {ratio:.4g}")


@needs_cuda
def test_rows() -> None:
    """A row has the same output and feature gradient alone and in every batch."""
    gen, total = _generator(500), 8704
    sigma = torch.rand(total, generator=gen).cuda()
    sigma[::7] = 0
    weights, grad = _weights(gen), _normal(gen, total, WIDTH)

    def run(rows):
        features = _miles_timestep_embedding(sigma[rows].to(BF16)).to(BF16)
        return timestep_condition(sigma[rows], *weights), _steps(features, *weights, grad[rows])

    batch, batch_steps = run(slice(None))
    assert _differing(batch, batch_steps["output"]) == 0
    slices = [slice(i, i + 1) for i in (*range(130), 4095, 4096, total - 1)]
    for rows in (2, 3, 8, 64, 127, 128, 129, 576, 4096, 4097, 8192):
        slices += [slice(0, rows), slice(total - rows, None)]
    for rows in slices:
        output, steps = run(rows)
        assert _differing(output, batch[rows]) == 0, rows
        for name in ("output", "features"):
            assert _differing(steps[name], batch_steps[name][rows]) == 0, (name, rows)
    # Code that uses the first row for all rows changes every row with another value.
    other = timestep_values(sigma) != timestep_values(sigma[:1])
    assert other.sum() > total // 2
    assert (batch[other] != batch[:1]).any(-1).all()

    for shape in ((2, 4352), (4, 32, 68), (total, 1)):
        output = timestep_condition(sigma.view(shape), *weights)
        assert _differing(output, batch.view(*shape, WIDTH)) == 0, shape
    per_token = timestep_condition(sigma[1:3, None].expand(-1, 4096), *weights)
    assert _differing(per_token, batch[1:3, None].expand(-1, 4096, -1)) == 0
    strided = timestep_condition(sigma.view(-1, 2)[:, 1], *weights)
    assert _differing(strided, batch[1::2]) == 0

    # A row that reads another row would take its NaN. Sigma itself cannot be NaN.
    features = _miles_timestep_embedding(sigma[:300].to(BF16)).to(BF16)
    features[130] = math.nan
    output = bf16_timestep_mlp(features, *weights)
    keep = torch.arange(300, device="cuda") != 130
    assert output[130].isnan().all() and _differing(output[keep], batch[:300][keep]) == 0

    embedder = _pinned("Flux3MLPEmbedder")
    if embedder is not None:
        native = embedder(256, WIDTH).to("cuda", BF16)
        native.in_layer.weight.data, native.out_layer.weight.data = weights
        features = _miles_timestep_embedding(sigma.to(BF16)).to(BF16)
        with torch.no_grad():
            alone = torch.cat([native(features[i : i + 1]) for i in range(4096)])
            for rows in (2, 4096):
                count = _differing(native(features[:rows]), alone[:rows])
                print(f"Miles on cuBLAS, {rows} rows, not asserted: {count} of {rows * WIDTH}")


# Gradients
@needs_cuda
@pytest.mark.parametrize("rows", [1, 4096])
@pytest.mark.parametrize("seed", range(20))
def test_gradients(seed: int, rows: int) -> None:
    gen = _generator(600 + seed)
    sigma = torch.rand(rows, generator=gen).cuda()
    sigma[1::7] = 0
    weight_in, weight_out = weights = _weights(gen)
    grad = _normal(gen, rows, WIDTH)
    features = _miles_timestep_embedding(sigma.to(BF16)).to(BF16)
    steps = _steps(features, *weights, grad)
    for name, value in _run(sigma, *weights, grad).items():
        assert _differing(value, steps[name]) == 0, name
    leaf = features.clone().requires_grad_()
    bf16_timestep_mlp(leaf, *weights).backward(grad)
    assert _differing(leaf.grad, steps["features"]) == 0

    # Each operation on the BF16 inputs that it received.
    linear, activated = steps["linear"], steps["activated"]
    grad_activated, grad_linear = steps["into the second layer"], steps["through the SiLU"]
    silu_input = linear.float().requires_grad_()
    F.silu(silu_input).backward(grad_activated.float())
    for name, before_rounding, exact, op_class in (
        (
            "into the second layer",
            gemm(grad, weight_out, out_dtype=FP32),
            grad.double() @ weight_out.double(),
            "reduction",
        ),
        (
            "weight_out",
            gemm(grad, activated, a_t=True, out_dtype=FP32),
            grad.double().T @ activated.double(),
            "reduction",
        ),
        (
            "through the SiLU",
            silu_input.grad,
            grad_activated.double() * _silu_derivative(linear.double()),
            "elementwise",
        ),
        (
            "features",
            gemm(grad_linear, weight_in, out_dtype=FP32),
            grad_linear.double() @ weight_in.double(),
            "reduction",
        ),
        (
            "weight_in",
            gemm(grad_linear, features, a_t=True, out_dtype=FP32),
            grad_linear.double().T @ features.double(),
            "reduction",
        ),
    ):
        assert before_rounding.dtype == FP32 and steps[name].dtype == BF16
        label = f"{rows} rows, {name}"
        _assert_tier(f"{label}, BF16", steps[name], exact, op_class, "gradient_accuracy")
        _assert_tier(f"{label}, FP32", before_rounding, exact, op_class, "gradient_accuracy")
        assert _differing(before_rounding.to(BF16), steps[name]) == 0, name


# Callers
@needs_cuda
def test_contexts() -> None:
    gen = _generator(700)
    sigma, weights = _sigma(EIGHT_SIGMAS), _weights(gen)
    args = (*weights, _normal(gen, 8, WIDTH))
    expected = _run(sigma, *args)

    def same(result):
        for name, value in result.items():
            assert _differing(value, expected[name]) == 0, name

    same(_run(sigma, *args))
    same(_run(sigma.to(BF16), *args))
    with torch.autocast("cuda", dtype=BF16):
        same(_run(sigma, *args))
    with torch.inference_mode():
        same({"output": timestep_condition(sigma, *weights)})
        with torch.autocast("cuda", dtype=BF16):
            same({"output": timestep_condition(sigma.to(BF16), *weights)})


@on_devices
def test_compiled_values(device) -> None:
    """The default ``torch.compile`` drops the BF16 rounding of the product."""
    sigma = _sigma(EIGHT_SIGMAS, device)

    def values(sigma):
        return timestep_values(sigma).float()

    for call in (values, timestep_values):
        try:
            compiled = torch.compile(call)(sigma)
        except torch._dynamo.exc.BackendCompilerFailed:  # no C++ compiler or setuptools
            pytest.skip("torch.compile cannot build code here")
        assert _differing(compiled, call(sigma)) == 0
        torch.compiler.reset()  # an earlier compiled version would be used again
        with pytest.raises(torch._dynamo.exc.TorchDynamoException):
            torch.compile(call, fullgraph=True)(sigma)


@needs_cuda
def test_compiled_condition(monkeypatch) -> None:
    gen = _generator(701)
    args = (_sigma(EIGHT_SIGMAS), *_weights(gen), _normal(gen, 8, WIDTH))
    expected = _run(*args)
    monkeypatch.setitem(globals(), "timestep_condition", torch.compile(timestep_condition))
    for name, value in _run(*args).items():
        assert _differing(value, expected[name]) == 0, name


@on_devices
def test_rejects_wrong_sigmas(device) -> None:
    good = _sigma([0.0, 0.25, 1.0], device)
    weights = (torch.ones(8, 256, dtype=BF16), torch.ones(8, 8, dtype=BF16))
    calls = (timestep_values, lambda sigma: timestep_condition(sigma, *weights))
    assert timestep_values(good).tolist() == [0.0, 250.0, 1000.0]

    def rejected(sigma, error, text):
        for call in calls:
            with pytest.raises(error, match=text):
                call(sigma)

    for dtype in (torch.float64, torch.float16, torch.int64, torch.bool):
        rejected(good.to(dtype), TypeError, "float32 or bfloat16")
    above = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0)).item()
    for value in (math.nan, math.inf, -math.inf, -1e-6, above, 892.0, 1000.0):
        for i in range(3):
            bad = good.clone()
            bad[i] = value
            rejected(bad, ValueError, r"\[0, 1\]")
    rejected(_sigma([892.0], device).to(BF16), ValueError, r"\[0, 1\]")
    rejected(good[:0], ValueError, "shape")
    rejected(good[0], ValueError, "shape")
    rejected(good.clone().requires_grad_(), ValueError, "gradient")


def test_rejects_wrong_weights_without_cuda() -> None:
    sigma = _sigma([0.5], "cpu")
    weight_in, weight_out = torch.ones(8, 256, dtype=BF16), torch.ones(8, 8, dtype=BF16)
    with pytest.raises(TypeError, match="bfloat16"):
        timestep_condition(sigma, weight_in.float(), weight_out)
    with pytest.raises(ValueError, match="CUDA"):
        timestep_condition(sigma, weight_in, weight_out)


@needs_cuda
def test_rejects_wrong_weights() -> None:
    sigma = _sigma([0.5, 0.0])
    weight_in = torch.ones(8, 256, dtype=BF16, device="cuda")
    weight_out = torch.ones(8, 8, dtype=BF16, device="cuda")
    assert timestep_condition(sigma, weight_in, weight_out).shape == (2, 8)
    for wrong in ((weight_in.float(), weight_out), (weight_in, weight_out.float())):
        with pytest.raises(TypeError, match="bfloat16"):
            timestep_condition(sigma, *wrong)
    for wrong in (
        (weight_out, weight_in),
        (weight_in[:, :-1], weight_out),
        (weight_in, weight_out[:, :-1]),
        (weight_in.cpu(), weight_out),
        (weight_in, weight_out.cpu()),
    ):
        with pytest.raises(ValueError):
            timestep_condition(sigma, *wrong)
    with pytest.raises(ValueError):
        timestep_condition(sigma.cpu(), weight_in, weight_out)
