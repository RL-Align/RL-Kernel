# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for the BF16 timestep MLP (RFC #1475 row 05).

The reference is FP64 with a rounding to BF16 after each linear layer and after the SiLU, as in
``QwenImage21TimestepProjEmbeddings`` / ``TimestepEmbedding`` of Diffusers 423ab905 in BF16.
Tiers come from the WS1 contract; the reference is scaled to RMS 1. In addition at most 1 % of the
elements may differ from the reference after the same rounding (RFC #1475, section 3).
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.wan_token_linear import gemm, wan_token_linear
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.embedding.bf16_timestep_mlp import bf16_timestep_mlp

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

BF16 = torch.bfloat16
WIDTHS = [4096, 3072]
MAX_CHANGED = 0.01
TIMESTEPS = (766.624, 1000.0, 928.97, 851.485, 673.281, 570.117, 327.4, 48.9)
CONTRACT = load_contract()


# FP64 reference
def _round_bf16(x: torch.Tensor) -> torch.Tensor:
    """Round finite FP64 values once to the BF16 grid, ties to even. The result stays FP64."""
    assert x.dtype == torch.float64 and torch.isfinite(x).all()
    exponent = torch.frexp(x).exponent.long().clamp(min=-125) - 8
    unit = ((exponent + 1023) << 52).view(torch.float64)  # 2**exponent, the spacing of BF16 at x
    rounded = torch.round(x / unit) * unit
    assert (rounded.abs() <= torch.finfo(BF16).max).all()
    return rounded


def _silu(x: torch.Tensor) -> torch.Tensor:
    return x / (1 + torch.exp(-x))


def _silu_derivative(x: torch.Tensor) -> torch.Tensor:
    gate = 1 / (1 + torch.exp(-x))
    return gate + x * gate / (1 + torch.exp(x))


def _reference(features, weight_in, weight_out, grad) -> dict[str, torch.Tensor]:
    """Forward and backward in FP64 with the BF16 rounding points; the results are not rounded."""
    f, w_in, w_out, g = (t.double() for t in (features, weight_in, weight_out, grad))
    linear = _round_bf16(f @ w_in.T)
    hidden = _silu(linear)
    activated = _round_bf16(hidden)
    grad_linear = _round_bf16(_round_bf16(g @ w_out) * _silu_derivative(linear))
    return {
        "hidden": hidden,
        "output": activated @ w_out.T,
        "features": grad_linear @ w_in,
        "weight_in": grad_linear.T @ f,
        "weight_out": g.T @ activated,
    }


# Checks
def _ratio(actual, reference, judgment: str, op_class: str) -> float:
    """Return the largest error divided by the WS1 limit of its element."""
    assert reference.dtype == torch.float64 and actual.shape == reference.shape
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
    rms = reference.square().mean().sqrt()
    assert rms > 0
    tier = resolve_tolerance(CONTRACT, judgment=judgment, op_class=op_class, dtype=actual.dtype)
    limit = tier.atol + tier.rtol * (reference / rms).abs()
    return ((actual.double() - reference).abs() / rms / limit).max().item()


def _assert_tier(name, actual, reference, judgment, op_class="reduction") -> None:
    """The value meets its tier, and the same value times 0, 0.5, 0.9 or 1.1 does not."""
    ratio = _ratio(actual, reference, judgment, op_class)
    wrong = {k: _ratio(actual * k, reference, judgment, op_class) for k in (0.0, 0.5, 0.9, 1.1)}
    print(f"{name}: x {ratio:.4f}; scaled", {k: round(v, 2) for k, v in wrong.items()})
    assert ratio <= 1, name
    for factor, value in wrong.items():
        assert value > 1, f"{name} times {factor} is accepted"


def _changed(actual, reference) -> torch.Tensor:
    """Return for each row the share of BF16 elements that differ from the rounded reference."""
    assert actual.dtype == BF16 and actual.shape == reference.shape
    assert torch.isfinite(actual).all()
    return (actual.double() != _round_bf16(reference)).double().mean(-1)


def _same_bits(actual, expected) -> bool:
    assert actual.dtype == expected.dtype == BF16 and actual.shape == expected.shape
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    bits = [t.detach().contiguous().view(torch.int16) for t in (actual, expected)]
    return torch.equal(*bits)


# Inputs and runs
def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)  # on the CPU: the same inputs on every GPU model


def _features(timesteps) -> torch.Tensor:
    """256 sinusoidal features, cosine first, of timesteps divided by 1,000 in BF16."""
    t = _round_bf16(_round_bf16(torch.as_tensor(timesteps, dtype=torch.float64)) / 1000)
    frequencies = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float64) / 128)
    angles = 1000 * t[:, None] * frequencies
    return _round_bf16(torch.cat([angles.cos(), angles.sin()], dim=-1)).to(BF16).cuda()


def _weights(gen, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Weights that give both linear layers an output RMS near 1."""
    weight_in = torch.randn(width, 256, generator=gen) * (2 / 256) ** 0.5
    weight_out = torch.randn(width, width, generator=gen) * (2.8 / width) ** 0.5
    return weight_in.to(BF16).cuda(), weight_out.to(BF16).cuda()


def _grad(gen, rows: int, width: int) -> torch.Tensor:
    return torch.randn(rows, width, generator=gen).to(BF16).cuda()


def _run(features, weight_in, weight_out, grad) -> dict[str, torch.Tensor]:
    # detach() keeps the memory layout of the arguments; clone() would not.
    leaves = [t.detach().requires_grad_() for t in (features, weight_in, weight_out)]
    output = bf16_timestep_mlp(*leaves)
    output.backward(grad)
    grads = dict(zip(("features", "weight_in", "weight_out"), (t.grad for t in leaves)))
    return {"output": output.detach(), **grads}


def _run_steps(features, weight_in, weight_out, grad) -> dict[str, torch.Tensor]:
    """The same MLP as three single operations, with the values and gradients between them."""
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
        "grad_activated": activated.grad,
        "grad_linear": linear.grad,
        "features": leaves[0].grad,
        "weight_in": leaves[1].grad,
        "weight_out": leaves[2].grad,
    }


# The reference and the checks themselves, without a GPU
def test_round_bf16_is_nearest_even() -> None:
    grid = torch.arange(0x7F80, dtype=torch.int32).to(torch.int16).view(BF16).double()
    low, high = grid[:-1], grid[1:]
    middle, step = (low + high) / 2, (high - low) * 2.0**-30
    even = torch.where(torch.arange(low.numel()) % 2 == 0, low, high)
    for sign in (1, -1):
        for x, expected in (
            (grid, grid),
            (middle, even),
            (middle - step, low),
            (middle + step, high),
        ):
            assert torch.equal(_round_bf16(sign * x), sign * expected)
    # Rounding to FP32 on the way moves values just beside a tie, so it is not the reference.
    assert not torch.equal((middle + step).float().to(BF16).double(), high)


def test_checks_reject_wrong_values() -> None:
    reference = torch.randn(8, 4096, dtype=torch.float64, generator=_generator(1))
    good = _round_bf16(reference).to(BF16)
    _assert_tier("rounded reference", good, reference, "forward_accuracy")
    assert _same_bits(good, good.clone()) and not _changed(good, reference).any()
    for value in (math.nan, math.inf):
        bad, bad_reference = good.clone(), reference.clone()
        bad[-1, -1] = bad_reference[-1, -1] = value
        for actual, expected in ((bad, reference), (good, bad_reference), (bad, bad_reference)):
            with pytest.raises(AssertionError):
                _ratio(actual, expected, "forward_accuracy", "reduction")
            with pytest.raises(AssertionError):
                _changed(actual, expected)
        with pytest.raises(AssertionError):
            _same_bits(bad, bad)
    with pytest.raises(AssertionError):
        _ratio(good, torch.zeros_like(reference), "forward_accuracy", "reduction")
    for check in (_changed, lambda a, r: _same_bits(a, good)):
        with pytest.raises(AssertionError):
            check(good.float(), reference)
    # One unit in the last place in 41 of 4,096 elements of each row is just above 1 %.
    for count, accepted in ((40, True), (41, False)):
        moved = good.clone()
        moved.view(torch.int16)[:, :count] += 1
        assert (_changed(moved, reference).mean() <= MAX_CHANGED) == accepted
        assert not _same_bits(moved, good)
    assert not _same_bits(torch.zeros(1, 1, dtype=BF16), -torch.zeros(1, 1, dtype=BF16))


def test_rejects_wrong_dtypes_and_cpu_tensors() -> None:
    f, w_in, w_out = (torch.ones(s, dtype=BF16) for s in ((2, 256), (32, 256), (32, 32)))
    for wrong in ((f.float(), w_in, w_out), (f, w_in.float(), w_out), (f.half(), w_in, w_out)):
        with pytest.raises(TypeError):
            bf16_timestep_mlp(*wrong)
    with pytest.raises(ValueError):
        bf16_timestep_mlp(f, w_in, w_out)


@needs_cuda
def test_rejects_wrong_shapes_and_devices() -> None:
    f, w_in, w_out = (torch.ones(s, dtype=BF16).cuda() for s in ((2, 256), (32, 256), (32, 32)))
    assert bf16_timestep_mlp(f, w_in, w_out).shape == (2, 32)
    for wrong in (
        (f, w_out, w_in),
        (f[:, :-1], w_in, w_out),
        (f, w_in, w_out[:, :-1]),
        (f[0], w_in, w_out),
        (f[None], w_in, w_out),
        (f[:0], w_in, w_out),
        (f, w_in[:0], w_out[:, :0]),
        (f, w_in, w_out[:0]),
        (f[:, :0], w_in[:, :0], w_out),
        (f.cpu(), w_in, w_out),
        (f, w_in.cpu(), w_out),
        (f, w_in, w_out.cpu()),
    ):
        with pytest.raises(ValueError):
            bf16_timestep_mlp(*wrong)
    for wrong in ((f.float(), w_in, w_out), (f, w_in.float(), w_out), (f, w_in, w_out.float())):
        with pytest.raises(TypeError):
            bf16_timestep_mlp(*wrong)


# The operator
@needs_cuda
@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("seed", range(5))
def test_rounding_points(width: int, seed: int) -> None:
    gen = _generator(100 + seed)
    features, (weight_in, weight_out) = _features(TIMESTEPS), _weights(gen, width)
    identity = torch.eye(width, dtype=BF16, device="cuda")
    activated = bf16_timestep_mlp(features, weight_in, identity)
    output = bf16_timestep_mlp(features, weight_in, weight_out)
    reference = _reference(features, weight_in, weight_out, torch.zeros_like(output))

    # The final output is counted against FP64 that starts from the SiLU output of the operator:
    # one SiLU value that rounds the other way shifts every output of its row.
    # The 1 % limit on it holds for these random weights, not for every checkpoint: do not reuse it
    # in a test on published weights.
    from_activated = activated.double() @ weight_out.double().T
    counts = {
        "SiLU output": _changed(activated, reference["hidden"]).mean().item(),
        "output from SiLU output": _changed(output, from_activated).mean().item(),
    }
    whole_chain = _changed(output, reference["output"]).mean().item()
    print("changed", counts, "whole chain (not asserted)", whole_chain)
    for name, share in counts.items():
        assert share <= MAX_CHANGED, name
    _assert_tier("SiLU output", activated, reference["hidden"], "forward_accuracy")
    _assert_tier("output", output, reference["output"], "forward_accuracy")

    # Without the rounding between the first linear layer and the SiLU, every row is above 1 %.
    joined = F.silu(wan_token_linear(features, weight_in, out_dtype=torch.float32)).to(BF16)
    share = _changed(joined, reference["hidden"])
    tier = _ratio(joined, reference["hidden"], "forward_accuracy", "reduction")
    print(f"joined: {share.min().item():.4f} to {share.max().item():.4f}, tier x {tier:.4f}")
    assert (share > MAX_CHANGED).all()
    # Without the rounding after the SiLU, or with the last rounding only, the output is too.
    linear = features.double() @ weight_in.double().T
    for name, hidden in (
        ("SiLU not rounded", _silu(_round_bf16(linear))),
        ("last rounding only", _silu(linear)),
    ):
        wrong = _round_bf16(hidden @ weight_out.double().T).to(BF16)
        share = _changed(wrong, from_activated)
        print(f"{name}: {share.min().item():.4f} to {share.max().item():.4f}")
        assert (share > MAX_CHANGED).all(), name


@needs_cuda
@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("seed", range(5))
def test_linears_before_rounding(width: int, seed: int) -> None:
    gen = _generator(200 + seed)
    args = (_features((*TIMESTEPS, 0.0)), *_weights(gen, width), _grad(gen, 9, width))
    public, steps = _run(*args), _run_steps(*args)
    for name, x, weight, grad, bytes_of in (
        (
            "linear in",
            args[0],
            args[1],
            steps["grad_linear"],
            (steps["linear"], public["features"], public["weight_in"]),
        ),
        (
            "linear out",
            steps["activated"],
            args[2],
            args[3],
            (public["output"], steps["grad_activated"], public["weight_out"]),
        ),
    ):
        fp32 = {"out_dtype": torch.float32}
        x64, weight64, grad64 = x.double(), weight.double(), grad.double()
        values = (
            ("output", wan_token_linear(x, weight, **fp32), x64 @ weight64.T),
            ("input gradient", gemm(grad, weight, **fp32), grad64 @ weight64),
            ("weight gradient", gemm(grad, x, a_t=True, **fp32), grad64.T @ x64),
        )
        for (part, value, reference), rounded in zip(values, bytes_of):
            assert value.dtype == torch.float32
            judgment = "forward_accuracy" if part == "output" else "gradient_accuracy"
            _assert_tier(f"{name}, {part} FP32", value, reference, judgment)
            assert _same_bits(value.to(BF16), rounded), f"{name}, {part}"


def _assert_each_operation(steps, features, weight_in, weight_out, grad) -> None:
    """Grade the backward of each operation on the BF16 inputs that it received."""
    linear, activated, grad_activated, grad_linear, f, w_in, w_out, g = (
        t.double()
        for t in (
            *(steps[k] for k in ("linear", "activated", "grad_activated", "grad_linear")),
            features,
            weight_in,
            weight_out,
            grad,
        )
    )
    silu_grad = grad_activated * _silu_derivative(linear)
    for name, reference, op_class in (
        ("weight_out", g.T @ activated, "reduction"),
        ("grad_activated", g @ w_out, "reduction"),
        ("grad_linear", silu_grad, "elementwise"),
        ("weight_in", grad_linear.T @ f, "reduction"),
        ("features", grad_linear @ w_in, "reduction"),
    ):
        _assert_tier(f"operation {name}", steps[name], reference, "gradient_accuracy", op_class)


def _assert_public_is_steps(public, steps) -> None:
    for name, value in public.items():
        assert _same_bits(value, steps[name]), name


@needs_cuda
@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("seed", range(20))
def test_gradients(width: int, seed: int) -> None:
    gen = _generator(300 + seed)
    rows = (3, 5, 9)[seed % 3]
    features = _features((*TIMESTEPS[: rows - 1], 0.0))
    args = (features, *_weights(gen, width), _grad(gen, rows, width))
    public, steps, reference = _run(*args), _run_steps(*args), _reference(*args)
    _assert_public_is_steps(public, steps)
    _assert_each_operation(steps, *args)
    for name in ("features", "weight_in", "weight_out"):
        _assert_tier(f"MLP {name}", public[name], reference[name], "gradient_accuracy")


@needs_cuda
@pytest.mark.parametrize("seed", range(5))
def test_gradients_that_cancel(seed: int) -> None:
    """Equal timesteps whose output gradients sum to zero: ``weight_in`` is graded per operation.

    Its sum over nearly opposite rows keeps mostly the BF16 rounding of the gradient between the
    layers, in the pinned code too, so its ratio over the whole MLP is printed and not asserted.
    """
    gen = _generator(400 + seed)
    weights = _weights(gen, 4096)
    grad = torch.randn(9, 4096, generator=gen)
    grad[:8] -= grad[:8].mean(0)
    grad[8] = 0
    args = (_features([766.624] * 8 + [0.0]), *weights, grad.to(BF16).cuda())
    public, steps, reference = _run(*args), _run_steps(*args), _reference(*args)
    _assert_public_is_steps(public, steps)
    _assert_each_operation(steps, *args)
    for name in ("features", "weight_out"):
        _assert_tier(f"MLP {name}", public[name], reference[name], "gradient_accuracy")
    ratio = _ratio(public["weight_in"], reference["weight_in"], "gradient_accuracy", "reduction")
    print(f"MLP weight_in (not asserted): x {ratio:.4f}")


@needs_cuda
@pytest.mark.parametrize("width", WIDTHS)
def test_rows(width: int) -> None:
    """A row has the same output and feature gradient alone and in a batch."""
    gen, total = _generator(500), 130
    # Multiples of 4 stay different after the BF16 rounding, so no two rows are equal.
    features = _features(4 * torch.randperm(250, generator=gen)[:total])
    assert features.float().unique(dim=0).shape[0] == total
    weights, grad = _weights(gen, width), _grad(gen, total, width)
    batch = _run(features, *weights, grad)
    slices = [(i, i + 1) for i in range(total)]
    for rows in (2, 5, 10, 64, 128):
        slices += [(start, start + rows) for start in (0, 1, total - rows)]
    for start, stop in slices:
        part = _run(features[start:stop], *weights, grad[start:stop])
        for name in ("output", "features"):
            assert _same_bits(part[name], batch[name][start:stop]), (name, start, stop)

    # Code that uses the first row for all rows gives another output in every other row.
    first = bf16_timestep_mlp(features[:1].repeat(total, 1), *weights)
    assert (first != batch["output"]).any(-1)[1:].all()

    # Whether the dense BF16 kernel of PyTorch has this property depends on the GPU model.
    def native(x):
        return F.linear(F.silu(F.linear(x, weights[0])), weights[1])

    alone = torch.cat([native(row) for row in features.split(1)])
    print("PyTorch, values that differ alone and in the batch:", (alone != native(features)).sum())


@needs_cuda
@pytest.mark.parametrize("width", WIDTHS)
def test_layouts(width: int) -> None:
    """Memory layout, BF16 autocast and a repeat change no bit of the output and the gradients."""

    def transposed(x):
        return x.t().contiguous().t()

    def strided(x):
        buffer = torch.full((2 * x.shape[0], 2 * x.shape[1]), math.nan, dtype=BF16, device="cuda")
        buffer[::2, ::2] = x
        return buffer[::2, ::2]

    gen = _generator(600)
    args = (_features((*TIMESTEPS, 0.0)), *_weights(gen, width), _grad(gen, 9, width))
    expected = _run(*args)
    results = {"repeat": _run(*args)}
    for layout in (transposed, strided):
        views = [layout(x) for x in args]
        assert not any(x.is_contiguous() for x in views)
        results[layout.__name__] = _run(*views)
    with torch.autocast("cuda", dtype=BF16):
        results["autocast"] = _run(*args)
    for case, result in results.items():
        for name, value in expected.items():
            assert _same_bits(result[name], value), (case, name)
    scaled = _run(*args[:3], args[3] * 1.0078125)
    for name in ("features", "weight_in", "weight_out"):
        assert not _same_bits(scaled[name], expected[name]), name
