# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the Wan FA4 shared validation helper."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.validation.operators.wan_attention_fa4 import (
    CHUNK_SIZE,
    HEAD_DIM,
    LEGAL_HEADS,
    PARITY_SHAPES,
    QUALIFY_SHAPES,
    RMS_RANGE,
    SCALE,
    WanAttentionReferenceResult,
    WanAttentionShape,
    assert_bits_equal,
    assert_tensor_mapping_bits_equal,
    bits_equal,
    check_reference_rms,
    chunked_fp32_attention_reference,
    chunked_reference_parity,
    compare_attention_results,
    compare_tensor,
    default_seed,
    make_wan_inputs,
    native_fp32_attention_reference,
    strict_fp32_context,
)

pytestmark = [pytest.mark.ws1]


def test_wan_reference_constants_and_shape_matrix_cpu():
    assert CHUNK_SIZE == 256
    assert HEAD_DIM == 128
    assert LEGAL_HEADS == (12, 24)
    assert math.isclose(SCALE, 1.0 / math.sqrt(128.0), rel_tol=0.0, abs_tol=1e-15)
    assert PARITY_SHAPES == ((512, 512), (1024, 512), (1024, 1024), (2048, 1024), (129, 512))
    assert [
        (shape.kind, shape.heads, shape.q_tokens, shape.kv_tokens, shape.batch)
        for shape in QUALIFY_SHAPES
    ] == [
        ("self", 12, 32760, 32760, 1),
        ("self", 24, 32760, 32760, 1),
        ("cross", 12, 32760, 512, 1),
        ("cross", 12, 32760, 1024, 1),
        ("cross", 24, 32760, 512, 1),
        ("cross", 24, 32760, 1024, 1),
    ]


def test_wan_shape_validation_and_distinct_shape_seeds_cpu():
    with pytest.raises(ValueError, match="kind"):
        WanAttentionShape("other", 12, 8, 8)
    with pytest.raises(ValueError, match="heads"):
        WanAttentionShape("self", 16, 8, 8)
    with pytest.raises(ValueError, match="q_tokens == kv_tokens"):
        WanAttentionShape("self", 12, 8, 9)
    assert WanAttentionShape("cross", 12, 8, 8).kind == "cross"
    assert WanAttentionShape("cross", 12, 8, 16).kind == "cross"
    with pytest.raises(ValueError, match="positive"):
        WanAttentionShape("self", 12, 0, 0)

    required_shapes = [
        WanAttentionShape(kind, heads, q_tokens, kv_tokens)
        for kind, heads, q_tokens, kv_tokens in [
            ("self", 12, 32760, 32760),
            ("self", 24, 32760, 32760),
            ("cross", 12, 32760, 512),
            ("cross", 12, 32760, 1024),
            ("cross", 24, 32760, 512),
            ("cross", 24, 32760, 1024),
        ]
    ]
    seeds = [default_seed(shape) for shape in required_shapes]
    assert len(set(seeds)) == len(seeds)
    assert seeds == [default_seed(shape) for shape in required_shapes]


def test_strict_fp32_context_restores_state_cpu():
    previous_precision = torch.get_float32_matmul_precision()
    previous_matmul = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn = torch.backends.cudnn.allow_tf32
    with strict_fp32_context("cpu"):
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        if previous_precision != "highest":
            assert torch.get_float32_matmul_precision() == "highest"
    assert torch.get_float32_matmul_precision() == previous_precision
    assert torch.backends.cuda.matmul.allow_tf32 is previous_matmul
    assert torch.backends.cudnn.allow_tf32 is previous_cudnn


def test_bits_equal_negative_controls_cpu():
    reference = torch.tensor([1.0, -2.0, 0.0], dtype=torch.bfloat16)
    assert bits_equal(reference, reference.clone())
    assert_bits_equal(reference, reference.clone(), name="same")

    positive_zero = torch.tensor([0.0], dtype=torch.bfloat16)
    negative_zero = torch.tensor([-0.0], dtype=torch.bfloat16)
    assert not bits_equal(positive_zero, negative_zero)
    with pytest.raises(AssertionError, match="raw bits differ"):
        assert_bits_equal(positive_zero, negative_zero, name="signed_zero")

    flipped = reference.clone()
    raw = flipped.view(torch.uint8).clone()
    raw[0] ^= 0x01
    flipped = raw.view(torch.bfloat16)
    assert not bits_equal(reference, flipped)
    with pytest.raises(AssertionError, match="raw bits differ"):
        assert_bits_equal(reference, flipped, name="single_bit")

    fp32 = torch.tensor([1.0], dtype=torch.float32)
    fp32_flipped = fp32.clone()
    fp32_raw = fp32_flipped.view(torch.uint8).clone()
    fp32_raw[0] ^= 0x80
    fp32_flipped = fp32_raw.view(torch.float32)
    assert not bits_equal(fp32, fp32_flipped)

    nan_values = torch.tensor([float("nan")], dtype=torch.bfloat16)
    assert not bits_equal(nan_values, nan_values.clone())
    with pytest.raises(AssertionError, match="non-finite"):
        assert_bits_equal(nan_values, nan_values.clone(), name="nan")

    with pytest.raises(AssertionError, match="shape mismatch"):
        assert_bits_equal(reference, reference[:2], name="shape")
    with pytest.raises(AssertionError, match="dtype mismatch"):
        assert_bits_equal(reference, reference.float(), name="dtype")


def test_tensor_mapping_bits_detects_simulated_nondeterministic_backward_cpu():
    actual = {
        "out": torch.ones(2, dtype=torch.bfloat16),
        "dq": torch.ones(2, dtype=torch.bfloat16),
        "dk": torch.ones(2, dtype=torch.bfloat16),
        "dv": torch.ones(2, dtype=torch.bfloat16),
    }
    expected = {key: value.clone() for key, value in actual.items()}
    assert_tensor_mapping_bits_equal(actual, expected, label="repeat")
    corrupted = {key: value.clone() for key, value in expected.items()}
    raw = corrupted["dk"].view(torch.uint8).clone()
    raw[0] ^= 0x01
    corrupted["dk"] = raw.view(torch.bfloat16)
    with pytest.raises(AssertionError, match="repeat.dk"):
        assert_tensor_mapping_bits_equal(actual, corrupted, label="repeat")
    with pytest.raises(AssertionError, match="keys differ"):
        assert_tensor_mapping_bits_equal(actual, {"out": actual["out"]}, label="repeat")


def test_compare_tensor_uses_ws1_limits_and_negative_control_cpu():
    contract = load_contract()
    reference = torch.linspace(-1.0, 1.0, 32, dtype=torch.float32)
    candidate = reference.to(torch.bfloat16)
    for judgment, name in (
        ("forward_accuracy", "out"),
        ("gradient_accuracy", "dq"),
    ):
        limit = resolve_tolerance(
            contract,
            judgment=judgment,
            op_class="attention",
            dtype=torch.bfloat16,
        )
        report = compare_tensor(
            name,
            candidate,
            reference,
            judgment=judgment,
            dtype=torch.bfloat16,
            contract=contract,
        )
        assert report["passed"]
        assert report["atol"] == limit.atol
        assert report["rtol"] == limit.rtol
        assert report["max_abs"] <= limit.atol
        assert report["dtype_ok"] and report["shape_ok"] and report["finite"]

    perturbed = candidate.clone()
    perturbed[0] = perturbed[0] + 2.0 * report["atol"]
    failed = compare_tensor(
        "out",
        perturbed,
        reference,
        judgment="forward_accuracy",
        dtype=torch.bfloat16,
        contract=contract,
    )
    assert not failed["passed"]
    assert failed["error"] is not None
    assert failed["max_abs"] > report["atol"]

    shape_failed = compare_tensor(
        "out",
        candidate[:16],
        reference,
        judgment="forward_accuracy",
        dtype=torch.bfloat16,
        contract=contract,
    )
    assert not shape_failed["passed"]
    assert not shape_failed["shape_ok"]

    dtype_failed = compare_tensor(
        "out",
        reference.clone(),
        reference,
        judgment="forward_accuracy",
        dtype=torch.bfloat16,
        contract=contract,
    )
    assert not dtype_failed["passed"]
    assert not dtype_failed["dtype_ok"]


def test_check_reference_rms_range_and_degenerate_cpu():
    def result(out, dq, dk, dv):
        return WanAttentionReferenceResult(out=out, dq=dq, dk=dk, dv=dv)

    good = result(
        torch.ones(1, 4, 2, 2),
        torch.ones(1, 4, 2, 2),
        torch.ones(1, 4, 2, 2),
        torch.ones(1, 4, 2, 2),
    )
    report = check_reference_rms(good, label="good", raise_on_error=False)
    assert report["passed"] and report["degenerate"] == []
    assert all(value == pytest.approx(1.0) for value in report["rms"].values())

    out_of_range = result(
        torch.ones(1, 4, 2, 2) * 2.0,
        torch.ones(1, 4, 2, 2),
        torch.ones(1, 4, 2, 2),
        torch.ones(1, 4, 2, 2),
    )
    report = check_reference_rms(
        out_of_range,
        label="bad",
        rms_range=RMS_RANGE,
        raise_on_error=False,
    )
    assert not report["passed"]
    with pytest.raises(AssertionError, match="RMS values"):
        check_reference_rms(out_of_range, label="bad")

    degenerate = result(
        torch.ones(1, 1, 2, 2),
        torch.zeros(1, 1, 2, 2),
        torch.zeros(1, 1, 2, 2),
        torch.ones(1, 1, 2, 2),
    )
    report = check_reference_rms(degenerate, label="one_key", raise_on_error=False)
    assert report["passed"]
    assert report["degenerate"] == ["dk", "dq"]

    nonfinite = result(
        torch.full((1, 4, 2, 2), float("nan")),
        torch.ones(1, 4, 2, 2),
        torch.ones(1, 4, 2, 2),
        torch.ones(1, 4, 2, 2),
    )
    assert not check_reference_rms(nonfinite, raise_on_error=False)["passed"]


def test_chunked_reference_parity_cpu():
    report = chunked_reference_parity(
        device="cpu",
        heads=2,
        shapes=((17, 17), (23, 11), (19, 31), (33, 17)),
        chunk_size=8,
    )
    assert report["passed"]
    assert report["chunk_size"] == 8
    assert len(report["shapes"]) == 4
    kinds = {item["kind"] for item in report["shapes"]}
    assert kinds == {"self", "cross"}
    for item in report["shapes"]:
        assert item["passed"]
        for name in ("out", "dq", "dk", "dv"):
            comparison = item["comparisons"][name]
            assert comparison["passed"], comparison
            assert comparison["max_abs"] <= comparison["atol"] + 1e-7
            assert comparison["atol"] == pytest.approx(1e-4)
            assert comparison["rtol"] == pytest.approx(1e-4)


def test_chunked_reference_rejects_causal_and_shape_errors_cpu():
    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    g = torch.randn_like(q)
    with pytest.raises(ValueError, match="non-causal"):
        chunked_fp32_attention_reference(q, k, k, g, causal=True)
    with pytest.raises(ValueError, match="chunk_size"):
        chunked_fp32_attention_reference(q, k, k, g, chunk_size=0)
    with pytest.raises(ValueError, match="grad_out"):
        chunked_fp32_attention_reference(q, k, k, g[:, :4])
    with pytest.raises(ValueError, match="k/v"):
        chunked_fp32_attention_reference(q, k, k[:, :7], g)
    with pytest.raises(ValueError, match="non-empty"):
        chunked_fp32_attention_reference(q[:, :0], k, k, g[:, :0])


def test_wan_inputs_calibration_cpu():
    for shape in (
        WanAttentionShape("cross", 12, 32, 64),
        WanAttentionShape("self", 12, 24, 24),
        WanAttentionShape("self", 12, 1, 1),
    ):
        inputs = make_wan_inputs(
            shape,
            device="cpu",
            probe_queries=16,
            chunk_size=16,
        )
        assert inputs.q.shape == (1, shape.q_tokens, shape.heads, HEAD_DIM)
        assert inputs.k.shape == (1, shape.kv_tokens, shape.heads, HEAD_DIM)
        assert inputs.v.shape == inputs.k.shape
        assert inputs.grad_out.shape == inputs.q.shape
        for tensor in (inputs.q, inputs.k, inputs.v, inputs.grad_out):
            assert tensor.dtype is torch.bfloat16
            assert tensor.is_contiguous()
            assert torch.isfinite(tensor).all()
        assert all(
            isinstance(value, float) and math.isfinite(value) and value > 0.0
            for value in inputs.scales.values()
        )
        assert 1 <= inputs.calibration_iterations <= 12
        reference = chunked_fp32_attention_reference(
            inputs.q,
            inputs.k,
            inputs.v,
            inputs.grad_out,
            chunk_size=16,
        )
        report = check_reference_rms(reference, label=shape.label, raise_on_error=False)
        assert report["passed"], report
        if shape.q_tokens == 1 and shape.kv_tokens == 1:
            assert report["degenerate"] == ["dk", "dq"]
            assert report["rms"]["dq"] == 0.0
            assert report["rms"]["dk"] == 0.0

    distinct_shapes = (
        WanAttentionShape("cross", 12, 32, 64),
        WanAttentionShape("cross", 24, 32, 64),
        WanAttentionShape("cross", 12, 32, 128),
    )
    tensors = [
        make_wan_inputs(shape, device="cpu", probe_queries=16, chunk_size=16).q
        for shape in distinct_shapes
    ]
    assert not bits_equal(tensors[0], tensors[1])
    assert not bits_equal(tensors[0], tensors[2])


def test_compare_attention_results_reports_all_four_tensors_cpu():
    reference = WanAttentionReferenceResult(
        out=torch.randn(1, 8, 2, 128, dtype=torch.float32),
        dq=torch.randn(1, 8, 2, 128, dtype=torch.float32),
        dk=torch.randn(1, 8, 2, 128, dtype=torch.float32),
        dv=torch.randn(1, 8, 2, 128, dtype=torch.float32),
    )
    candidate = WanAttentionReferenceResult(
        out=reference.out.to(torch.bfloat16),
        dq=reference.dq.to(torch.bfloat16),
        dk=reference.dk.to(torch.bfloat16),
        dv=reference.dv.to(torch.bfloat16),
    )
    report = compare_attention_results(candidate, reference, dtype=torch.bfloat16)
    assert report["passed"]
    assert set(report["comparisons"]) == {"out", "dq", "dk", "dv"}
    assert report["comparisons"]["out"]["judgment"] == "forward_accuracy"
    for name in ("dq", "dk", "dv"):
        assert report["comparisons"][name]["judgment"] == "gradient_accuracy"
    native = native_fp32_attention_reference(
        reference.out.to(torch.bfloat16),
        reference.dv.to(torch.bfloat16),
        reference.dv.to(torch.bfloat16),
        reference.out.to(torch.bfloat16),
    )
    assert native.out.dtype is torch.float32
