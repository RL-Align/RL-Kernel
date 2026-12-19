# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from rl_engine.validation.ablation.qwen4_hc import (
    CAST_POINTS,
    first_drift,
    lowrank_trace,
    write_back_trace,
)

pytestmark = pytest.mark.unit


def test_cast_points_and_injection_follow_projection_order():
    assert CAST_POINTS == ("down", "silu", "up")
    x = torch.ones((1, 16), dtype=torch.bfloat16)
    trace = lowrank_trace(x, torch.ones(8, 16), torch.ones(16, 4))
    assert tuple(trace) == ("down", "injection", "silu", "up", "mixed")
    assert trace["injection"].shape == (1, 4)
    changed = dict(trace, injection=-trace["injection"], mixed=-trace["mixed"])
    assert first_drift(trace, changed) == {"tensor": "injection", "bit_mismatched_elements": 4}


def test_projection_inputs_must_be_matrices_with_matching_width():
    x = torch.ones((1, 16), dtype=torch.bfloat16)
    down, up = torch.ones(4, 16), torch.ones(16, 4)
    with pytest.raises(ValueError, match="down_weight input width"):
        lowrank_trace(x, down[:, :-1], up)
    for args in ((x[0], down, up), (x, down[0], up), (x, down, up[0])):
        with pytest.raises(ValueError, match="matrices"):
            lowrank_trace(*args)


def test_gate_width_cannot_broadcast_across_hidden_dimension():
    x = torch.ones((1, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="up_weight output width"):
        lowrank_trace(x, torch.ones(4, 16), torch.ones(4, 4))


def test_first_drift_rejects_incompatible_traces():
    x = torch.zeros(2)
    for lhs, rhs in (({"x": x}, {}), ({}, {"x": x})):
        with pytest.raises(ValueError, match="tensor names"):
            first_drift(lhs, rhs)
    with pytest.raises(ValueError, match="execution order"):
        first_drift({"down": x, "up": x}, {"up": x, "down": x})
    for other in (x.reshape(1, 2), x.bfloat16()):
        with pytest.raises(ValueError, match="shape or dtype differs for x"):
            first_drift({"x": x}, {"x": other})


@pytest.mark.parametrize("point", CAST_POINTS)
def test_cast_ablation_reports_the_changed_boundary(point):
    generator = torch.Generator().manual_seed(26)
    inputs = tuple(
        torch.randn(shape, generator=generator).bfloat16() for shape in ((5, 16), (8, 16), (16, 4))
    )
    strict = lowrank_trace(*inputs)
    variant = lowrank_trace(*inputs, omit_cast=point)
    drift = first_drift(strict, variant)
    assert drift is not None, f"omitting cast {point!r} produced no drift"
    assert drift["tensor"] == point
    assert int(drift["bit_mismatched_elements"]) > 0
    assert torch.equal(strict["injection"], variant["injection"])


def test_stream_order_ablation_exposes_fp32_cancellation():
    normalized = torch.tensor([[2.0**26, 1.0, -(2.0**26), 1.0]], dtype=torch.bfloat16)
    weights = (
        torch.zeros((1, 4), dtype=normalized.dtype),
        torch.zeros((4, 1), dtype=normalized.dtype),
    )
    strict = lowrank_trace(normalized, *weights)
    other_order = lowrank_trace(normalized, *weights, stream_order=(0, 2, 1, 3))
    assert first_drift(strict, other_order) == {"tensor": "mixed", "bit_mismatched_elements": 1}


def test_residual_product_rounding_is_observable_before_normalization():
    residual = torch.tensor([[-1.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16)
    block = torch.ones((1, 1), dtype=residual.dtype)
    injection = torch.tensor([[0.02, 0.0, 0.0, 0.0]], dtype=residual.dtype)
    strict = write_back_trace(residual, block, injection)
    eager = write_back_trace(residual, block, injection, round_product=True)
    # The gain 2 * sigmoid(0.02 / 4) rounds to 1 in BF16, cancelling the -1 residual.
    assert strict[0, 0] > 0
    assert eager[0, 0] == 0


def test_bitwise_comparison_detects_signed_zero_and_supports_empty():
    zeros = torch.zeros(2, dtype=torch.bfloat16)
    assert first_drift({"x": zeros[:0]}, {"x": zeros[:0]}) is None
    assert first_drift({"x": zeros}, {"x": -zeros}) == {
        "tensor": "x",
        "bit_mismatched_elements": 2,
    }
    tracked = torch.ones(2, dtype=torch.bfloat16, requires_grad=True)
    assert first_drift({"x": tracked}, {"x": tracked.clone()}) is None


@pytest.mark.parametrize("rows", [3, 6])
def test_lowrank_trace_rejects_truncated_or_partial_injection_rows(rows):
    normalized = torch.zeros((2, 16), dtype=torch.bfloat16)
    down_weight = torch.zeros((rows, 16), dtype=torch.bfloat16)
    up_weight = torch.zeros((16, 4), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="down_weight"):
        lowrank_trace(normalized, down_weight, up_weight)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_trace_helpers_require_bfloat16_inputs(dtype):
    x = torch.zeros((2, 16), dtype=dtype)
    down = torch.zeros((4, 16), dtype=dtype)
    up = torch.zeros((16, 4), dtype=dtype)
    with pytest.raises(ValueError, match="bfloat16"):
        lowrank_trace(x, down, up)
    with pytest.raises(ValueError, match="bfloat16"):
        write_back_trace(x, torch.zeros((2, 4), dtype=dtype), torch.zeros((2, 4), dtype=dtype))
