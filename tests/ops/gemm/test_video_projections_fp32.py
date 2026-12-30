# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Accuracy, actual autograd and logical-row invariance of both H3 FP32 video projections."""

import json
from importlib import import_module

import pytest
import torch

from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.gemm.video_input_projection_fp32 import VideoInputProjectionFP32Op
from rl_engine.ops.gemm.video_output_projection_fp32 import VideoOutputProjectionFP32Op
from tests.ops.gemm._video_projection import (
    assert_accuracy,
    assert_bytes,
    assert_result_accuracy,
    backend_op,
    check_accuracy_and_bi,
    check_parameter_bi,
    logical_keys,
    projection_data,
    reference,
    requires_sm90,
    run,
)


@pytest.fixture(params=["input", "output"])
def kind(request):
    return request.param


def _cpu_op(kind):
    base = {"input": VideoInputProjectionFP32Op, "output": VideoOutputProjectionFP32Op}[kind]

    class CPUAdapter(base):
        family = "pytorch"

        def _check_backend(self, x):
            pass

    return CPUAdapter()


@pytest.mark.parametrize("with_bias", [False, True])
def test_cpu_reference_matches_fp64_linear(kind, with_bias):
    data = projection_data(kind, 3, "cpu")
    if not with_bias:
        data[2] = None
    actual = reference(kind, data)
    x, weight, bias, grad = [None if value is None else value.double() for value in data]
    output = x @ weight.t()
    if bias is not None:
        output = output + bias
    expected = (output, grad @ weight, grad.t() @ x, None if bias is None else grad.sum(0))
    assert_result_accuracy(
        actual, tuple(None if value is None else value.float() for value in expected)
    )


@pytest.mark.parametrize("with_bias", [False, True])
def test_cpu_reference_and_input_only_gradient(kind, with_bias):
    data = projection_data(kind, 3, "cpu")
    x, weight, bias, grad = data
    if not with_bias:
        bias = data[2] = None
    x.requires_grad_(True)
    output = _cpu_op(kind)(x, weight, bias)
    output.backward(grad)
    expected = reference(kind, data)
    assert_accuracy(output, expected[0], "forward_accuracy")
    assert_accuracy(x.grad, expected[1], "gradient_accuracy")
    assert weight.grad is None
    assert bias is None or bias.grad is None


@pytest.mark.parametrize("frozen", ["weight", "bias", "both"])
def test_frozen_parameter_registration(kind, frozen):
    result = run(
        _cpu_op(kind),
        projection_data(kind, 2, "cpu"),
        logical_keys(2, "cpu"),
        train_weight=frozen not in ("weight", "both"),
        train_bias=frozen not in ("bias", "both"),
    )
    assert (result[2] is None) == (frozen in ("weight", "both"))
    assert (result[3] is None) == (frozen in ("bias", "both"))


def _benchmark_accuracy(kind):
    module = f"benchmarks.operators.gemm.benchmark_video_{kind}_projection_fp32"
    return import_module(module)._accuracy


@pytest.mark.parametrize("output", ["y", "dx", "dw", "dbias"])
@pytest.mark.parametrize(
    "candidate,gold_value,violations,non_finite",
    [
        (1.0, 1.0, 0, 0),
        (2.0, 1.0, 1, 0),
        (float("nan"), 1.0, 1, 1),
        (1.0, float("nan"), 1, 1),
        (float("inf"), 1.0, 1, 1),
        (1.0, float("inf"), 1, 1),
        (float("inf"), float("inf"), 1, 1),
        (-float("inf"), 1.0, 1, 1),
    ],
)
def test_benchmark_accuracy_rejects_non_finite(
    kind, output, candidate, gold_value, violations, non_finite
):
    names = ("y", "dx", "dw", "dbias")
    actual = [torch.ones(2) for _ in names]
    gold = [torch.ones(2) for _ in names]
    actual[names.index(output)][0] = candidate
    gold[names.index(output)][0] = gold_value
    report = _benchmark_accuracy(kind)(actual, gold)
    for name in names:
        assert report[name]["out_of_tolerance"] == (violations if name == output else 0)
        assert report[name]["non_finite_elements"] == (non_finite if name == output else 0)
    if non_finite:
        assert report[output]["max_abs_error"] is None
    json.dumps(report, allow_nan=False)


def test_benchmark_accuracy_checks_all_comparison_chunks(kind):
    # Cross the comparison's 4096-row boundary and include an interior dW column.
    shapes = ((4097, 2), (4097, 3), (2, 3), (4097, 2))
    actual = [torch.ones(shape) for shape in shapes]
    gold = [torch.ones(shape) for shape in shapes]
    actual[0][0, 0] = 2.0
    actual[0][-1, 1] = 4.0
    actual[1][-1, 2] = float("nan")
    actual[2][-1, 1] = -float("inf")
    gold[2][-1, 0] = float("inf")
    actual[3][-1, 1] += 1e-5
    report = _benchmark_accuracy(kind)(actual, gold)
    for name, a, b in zip(("y", "dx", "dw", "dbias"), actual, gold, strict=True):
        error = (a - b).abs()
        finite = torch.isfinite(a) & torch.isfinite(b)
        policy = report[name]
        limit = policy["atol"] + policy["rtol"] * b.abs()
        assert policy["out_of_tolerance"] == int(((error > limit) | ~finite).sum())
        assert policy["non_finite_elements"] == int((~finite).sum())
        assert policy["max_abs_error"] == (
            error.max().item() if torch.isfinite(error).all() else None
        )
        if kind == "output":
            assert policy["checked_elements"] == policy["total_elements"] == a.numel()
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "invalid,error_type,message",
    [
        ("dtype", TypeError, "x must have dtype torch.float32"),
        ("weight_dtype", TypeError, "weight must have dtype torch.float32"),
        ("bias_dtype", TypeError, "bias must have dtype torch.float32"),
        ("shape", ValueError, "x must have non-empty shape"),
        ("rank", ValueError, "x must have non-empty shape"),
        ("empty", ValueError, "x must have non-empty shape"),
        ("weight_shape", ValueError, "weight must have shape"),
        ("bias_shape", ValueError, "bias must have shape"),
        ("noncontiguous", ValueError, "x must be contiguous"),
        ("keys_dtype", ValueError, "logical_keys must be contiguous int64"),
        ("keys_shape", ValueError, "logical_keys must have shape"),
        ("missing_keys", TypeError, "parameter gradients require logical_keys"),
        ("parameter_id", ValueError, "parameter gradients require a non-empty parameter_id"),
        ("duplicates", ValueError, "active logical keys must be unique"),
        ("duplicates_across_uses", ValueError, "active logical keys must be unique"),
        ("session", RuntimeError, "parameter gradients require canonical_backward_session"),
    ],
)
def test_invalid_inputs(kind, invalid, error_type, message):
    x, weight, bias, _ = projection_data(kind, 2, "cpu")
    keys, parameter_id = logical_keys(2, "cpu"), "projection"
    k = x.shape[1]
    if invalid == "dtype":
        x = x.bfloat16()
    elif invalid == "weight_dtype":
        weight = weight.bfloat16()
    elif invalid == "bias_dtype":
        bias = bias.bfloat16()
    elif invalid == "shape":
        x = x[:, :-1].contiguous()
    elif invalid == "rank":
        x = x.reshape(1, 1, 2, k)
    elif invalid == "empty":
        x = x[:0]
    elif invalid == "weight_shape":
        weight = weight[:-1]
    elif invalid == "bias_shape":
        bias = bias[:-1]
    elif invalid == "noncontiguous":
        x = torch.empty(2, 2 * k)[:, ::2]
    elif invalid == "keys_dtype":
        keys = keys.int()
    elif invalid == "keys_shape":
        keys = keys[:1]
    elif invalid == "missing_keys":
        keys = None
    elif invalid == "parameter_id":
        parameter_id = " "
    elif invalid == "duplicates":
        keys.zero_()
    weight.requires_grad_(True)
    op = _cpu_op(kind)
    if invalid == "session":
        with pytest.raises(error_type, match=message):
            op(x, weight, bias, logical_keys=keys, parameter_id=parameter_id)
        return
    with canonical_backward_session():
        if invalid == "duplicates_across_uses":
            op(x, weight, bias, logical_keys=keys, parameter_id=parameter_id)
            # Each call has unique keys, but the second overlaps the first.
            keys = keys.clone()
            keys[:, 1] += 1
        with pytest.raises(error_type, match=message):
            op(x, weight, bias, logical_keys=keys, parameter_id=parameter_id)


@requires_sm90
@pytest.mark.parametrize("rows", [1, 9, 17, 65, 96, 97, 128, 129, 257])
@pytest.mark.parametrize("with_bias", [False, True])
def test_forward_and_actual_gradients(kind, rows, with_bias):
    data = projection_data(kind, rows)
    if not with_bias:
        data[2] = None
    actual = run(backend_op(kind), data, logical_keys(rows, "cuda"))
    assert_result_accuracy(actual, reference(kind, data))


@requires_sm90
@pytest.mark.parametrize("rows", [9, 65, 96, 97, 127, 128, 129, 257])
def test_parameter_bi_permutation_chunk_padding(kind, rows):
    check_parameter_bi(kind, projection_data(kind, rows))


@requires_sm90
@pytest.mark.parametrize(
    "seed,rows",
    [(seed, rows) for seed in (420, 421, 422, 423) for rows in (129, 13104)] + [(420, 5376)],
)
def test_standard_normal_long_reduction(kind, rows, seed):
    # Unscaled inputs expose cancellation error in the 5376-term dot, which the input projection
    # has in its input VJP and the output projection in its forward; dW reduces over rows.
    # At 5376 rows, the output projection's dbias shares the one-row forward GEMM shape.
    check_accuracy_and_bi(kind, projection_data(kind, rows, seed=seed, scaled=False))


@requires_sm90
@pytest.mark.parametrize("rows", [17, 129])
@pytest.mark.parametrize("frozen", ["weight", "bias", "both"])
def test_backend_frozen_parameters_preserve_trainable_gradients(kind, frozen, rows):
    op, data, keys = backend_op(kind), projection_data(kind, rows), logical_keys(rows, "cuda")
    expected, gold = list(run(op, data, keys)), list(reference(kind, data))
    actual = run(
        op,
        data,
        keys,
        train_weight=frozen not in ("weight", "both"),
        train_bias=frozen not in ("bias", "both"),
    )
    if frozen in ("weight", "both"):
        expected[2] = gold[2] = None
    if frozen in ("bias", "both"):
        expected[3] = gold[3] = None
    for value, full in zip(actual, expected, strict=True):
        assert_bytes(value, full)
    assert_result_accuracy(actual, gold)


@requires_sm90
@pytest.mark.parametrize("rows", [17, 129])
@pytest.mark.parametrize("expanded_upstream", [False, True])
def test_noncontiguous_upstream_and_forward_graph(kind, expanded_upstream, rows):
    op = backend_op(kind)
    x, weight, bias, grad = projection_data(kind, rows)
    # Cover both transposed random gradients and zero-stride expanded gradients.
    grad = (
        torch.ones((), device="cuda").expand_as(grad)
        if expanded_upstream
        else grad.t().contiguous().t()
    )
    assert not grad.is_contiguous()
    with canonical_backward_session() as session:
        output = op(
            x.requires_grad_(),
            weight.requires_grad_(),
            bias.requires_grad_(),
            logical_keys=logical_keys(rows, "cuda"),
            parameter_id="projection",
        )
        output.backward(grad)
        session.validate_complete()
    assert_result_accuracy(
        (output, x.grad, weight.grad, bias.grad), reference(kind, (x, weight, bias, grad))
    )
    with torch.no_grad():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                expected = op(x, weight, bias)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = op(x, weight, bias)
        graph.replay()
        assert_bytes(captured, expected)


@requires_sm90
def test_default_cuda_dispatch(kind):
    from rl_engine.runtime.registry import KernelRegistry

    op = KernelRegistry().get_op(f"video_{kind}_projection_fp32", device="cuda")
    assert op.backend_info()["backend_id"] == f"triton-video-{kind}-projection-fp32"
    x, weight, bias, _ = projection_data(kind, 3)
    with torch.no_grad():
        assert_bytes(op(x, weight, bias), backend_op(kind)(x, weight, bias))
