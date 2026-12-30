# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the sinusoidal timestep features, cosine first."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.embedding.timestep_features import timestep_features

_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
_DEVICES = ["cpu", pytest.param("cuda", marks=_needs_cuda)]
_PLACES = [
    ("cpu", "cpu"),
    pytest.param("cuda", "cpu", marks=_needs_cuda),
    pytest.param("cuda", "cuda", marks=_needs_cuda),
]
# None is a power of two, except the zero of the zero-timestep row.
_VALUES = (0.0, 0.7, 3.3, 20.019, 181.6, 769.53125, 927.734375, 1000.0)
_SMALL = (0.0, 0.013, 0.7, 1.9, 3.3, 5.1, 7.7, 9.9)


def _values(values, device):
    return torch.tensor(values, dtype=torch.float32, device=device)


def _upstream_fp32(values, table_device, dim=256, max_period=10000):
    """Formula of ``QwenImage21TemporalTimesteps`` in Diffusers 423ab905, after its factor."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=table_device)
        / half
    )
    args = values[:, None] * freqs[None].to(values.device)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _fp64(values, dim=256, max_period=10000.0):
    """Features and their derivative from the definition, on the CPU."""
    half = dim // 2
    freqs = torch.tensor([max_period ** (-k / half) for k in range(half)], dtype=torch.float64)
    args = values.detach().cpu().double()[:, None] * freqs
    features = torch.cat([args.cos(), args.sin()], dim=-1)
    return features, torch.cat([-freqs * args.sin(), freqs * args.cos()], dim=-1)


def _misses(actual, expected, op_class, dtype, judgment="forward_accuracy"):
    """Number of elements outside the WS1 tier; NaN and Inf count as outside."""
    limit = resolve_tolerance(load_contract(), judgment=judgment, op_class=op_class, dtype=dtype)
    actual, expected = actual.detach().cpu().double(), expected.detach().cpu().double()
    assert actual.shape == expected.shape and torch.isfinite(expected).all()
    inside = (actual - expected).abs() <= limit.atol + limit.rtol * expected.abs()
    return int((~inside).sum())


def _assert_same_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.float32
    assert torch.isfinite(actual).all()
    assert torch.equal(
        actual.detach().contiguous().view(torch.int32),
        expected.detach().contiguous().view(torch.int32),
    )


@pytest.mark.parametrize("device, table_device", _PLACES)
def test_features_match_upstream_formula(device, table_device):
    values = _values(_VALUES, device)
    actual = timestep_features(values, table_device=table_device)
    assert actual.device == values.device
    _assert_same_bits(actual, _upstream_fp32(values, table_device))


@pytest.mark.parametrize("device, table_device", _PLACES)
@pytest.mark.parametrize("dim, max_period", [(256, 10000.0), (6, 10000.0), (64, 500.0)])
def test_features_against_fp64(device, table_device, dim, max_period):
    def features(values):
        return timestep_features(
            _values(values, device), table_device=table_device, dim=dim, max_period=max_period
        )

    # In FP32 an argument near 1,000 is itself off by more than the FP32 limit, so the FP32
    # tier applies to small values and the BF16 tier to the features as the models use them.
    small, large = features(_SMALL), features(_VALUES)
    small_fp64, _ = _fp64(_values(_SMALL, "cpu"), dim, max_period)
    large_fp64, _ = _fp64(_values(_VALUES, "cpu"), dim, max_period)
    assert _misses(small, small_fp64, "elementwise", torch.float32) == 0
    assert _misses(large.bfloat16(), large_fp64, "elementwise", torch.bfloat16) == 0

    sine_first = small.roll(dim // 2, dims=-1)
    nearby_period, _ = _fp64(_values(_SMALL, "cpu"), dim, max_period * 1.01)
    for wrong in (sine_first, nearby_period, small * 0, small * 0.5, small * 1.1, small * math.nan):
        assert _misses(wrong, small_fp64, "elementwise", torch.float32) > 0
    sine_first = large.roll(dim // 2, dims=-1).bfloat16()
    assert _misses(sine_first, large_fp64, "elementwise", torch.bfloat16) > 0


@pytest.mark.parametrize("device, table_device", _PLACES)
def test_gradient_against_fp64(device, table_device):
    values = _values(_SMALL, device).requires_grad_()
    grad_out = torch.randn(len(_SMALL), 256, generator=torch.Generator().manual_seed(5))
    timestep_features(values, table_device=table_device).backward(grad_out.to(device))
    expected = (grad_out.double() * _fp64(values)[1]).sum(-1)
    scale = 1.0 / expected.pow(2).mean().sqrt()
    actual = values.grad.cpu().double()
    assert values.grad.dtype == torch.float32

    def misses(grad):
        return _misses(
            grad * scale, expected * scale, "reduction", torch.float32, "gradient_accuracy"
        )

    assert misses(actual) == 0
    for factor in (0.0, 0.5, 1.1, math.nan):
        assert misses(actual * factor) > 0


@pytest.mark.parametrize("device, table_device", _PLACES)
def test_row_alone_has_the_bits_of_the_batch(device, table_device):
    values = _values(_VALUES, device)
    batch = timestep_features(values, table_device=table_device)
    assert len({tuple(row) for row in batch.tolist()}) == len(_VALUES)
    for i in range(len(_VALUES)):
        alone = timestep_features(values[i : i + 1], table_device=table_device)
        _assert_same_bits(alone, batch[i : i + 1])
    strided = torch.stack([values, values + 1], dim=1)[:, 0]
    _assert_same_bits(timestep_features(strided, table_device=table_device), batch)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float64, torch.int64, torch.bool]
)
def test_other_dtypes_are_rejected(device, dtype):
    with pytest.raises(TypeError, match="float32"):
        timestep_features(torch.ones(2, dtype=dtype, device=device), table_device="cpu")


@pytest.mark.parametrize("shape", [(), (0,), (2, 1), (1, 1, 1)])
def test_other_shapes_are_rejected(shape):
    with pytest.raises(ValueError, match=r"\[N\]"):
        timestep_features(torch.ones(shape), table_device="cpu")


@pytest.mark.parametrize("dim", [255, 1, 0, -2, 256.0, True])
def test_bad_dim_is_rejected(dim):
    with pytest.raises(ValueError, match="dim"):
        timestep_features(torch.ones(1), table_device="cpu", dim=dim)


@pytest.mark.parametrize("max_period", [0.0, -1.0, math.inf, math.nan])
def test_bad_max_period_is_rejected(max_period):
    with pytest.raises(ValueError, match="max_period"):
        timestep_features(torch.ones(1), table_device="cpu", max_period=max_period)


def test_table_device_is_required_and_checked():
    with pytest.raises(TypeError, match="table_device"):
        timestep_features(torch.ones(1))
    for table_device in ("cuda", "cuda:0", "meta"):
        with pytest.raises(ValueError, match="table_device"):
            timestep_features(torch.ones(1), table_device=table_device)


@_needs_cuda
def test_table_device_must_be_the_device_of_the_values():
    values = torch.ones(1, device="cuda:0")
    for table_device in ("cuda:1", "meta"):
        with pytest.raises(ValueError, match="table_device"):
            timestep_features(values, table_device=table_device)
    by_index = timestep_features(values, table_device=values.device)
    _assert_same_bits(timestep_features(values, table_device="cuda"), by_index)


def test_autocast_and_default_dtype_do_not_change_the_bits():
    values = _values(_VALUES, "cpu")
    expected = timestep_features(values, table_device="cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _assert_same_bits(timestep_features(values, table_device="cpu"), expected)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        _assert_same_bits(timestep_features(values, table_device="cpu"), expected)
    finally:
        torch.set_default_dtype(previous)


@_needs_cuda
def test_autocast_does_not_change_the_bits_on_cuda():
    values = _values(_VALUES, "cuda")
    expected = timestep_features(values, table_device="cpu")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _assert_same_bits(timestep_features(values, table_device="cpu"), expected)


@pytest.mark.parametrize("device, table_device", _PLACES)
def test_compiled_features_have_the_eager_bits(device, table_device):
    """The default ``torch.compile`` has another cosine on the CPU and moves a CPU table to CUDA."""

    def features(values):
        return timestep_features(values, table_device=table_device)

    values = _values(_VALUES, device)
    try:
        direct = torch.compile(timestep_features)(values, table_device=table_device)
    except torch._dynamo.exc.BackendCompilerFailed:  # no C++ compiler or setuptools
        pytest.skip("torch.compile cannot build code here")
    _assert_same_bits(torch.compile(features)(values), features(values))
    _assert_same_bits(direct, features(values))
    torch.compiler.reset()  # an earlier compiled version would be used again
    with pytest.raises(torch._dynamo.exc.TorchDynamoException):
        torch.compile(timestep_features, fullgraph=True)(values, table_device=table_device)
