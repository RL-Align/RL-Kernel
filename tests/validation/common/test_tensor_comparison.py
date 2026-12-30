# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for shared raw-bit, metric and JSON comparison helpers."""

from __future__ import annotations

import json

import pytest
import torch

from rl_engine.validation.common.tensor_comparison import (
    dtype_name,
    json_safe,
    metric_fields,
    metric_stats,
    raw_bitwise_equal,
    raw_mismatch_stats,
    single_thread_context,
    within_dtype_budget,
    within_tolerance,
)

pytestmark = pytest.mark.unit


def test_raw_bitwise_and_mismatch_stats_edge_cases():
    a = torch.tensor([1.0, -0.0, float("nan"), 2.0], dtype=torch.float32)
    b = a.clone()
    assert raw_bitwise_equal(a, b)
    stats = raw_mismatch_stats(a, b)
    assert stats["bitwise_equal"] and stats["mismatched_elements"] == 0
    assert stats["expected_shape"] == [4]
    # NaN payloads and signed zero are bit-sensitive.
    nan_other = a.clone()
    nan_other[2] = torch.tensor(float("nan"), dtype=torch.float32)
    # Same quiet NaN payload may still compare bitwise; flip a payload bit explicitly.
    bits = nan_other.view(torch.int32)
    bits[2] = bits[2] ^ 1
    assert not raw_bitwise_equal(a, nan_other)
    mismatch = raw_mismatch_stats(a, nan_other)
    assert mismatch["mismatched_elements"] == 1 and mismatch["first_flat_index"] == 2
    signed = torch.tensor([-0.0], dtype=torch.float32)
    pos = torch.tensor([0.0], dtype=torch.float32)
    assert not raw_bitwise_equal(signed, pos)
    # Shape/dtype mismatch
    reshaped = a.reshape(2, 2)
    rm = raw_mismatch_stats(a, reshaped)
    assert rm["shape_match"] is False and rm["dtype_match"] is True
    assert rm["bitwise_equal"] is False and rm["mismatched_elements"] is None
    assert rm["total_elements"] == 4
    reinterpreted = a.view(torch.int32)
    rd = raw_mismatch_stats(a, reinterpreted)
    assert rd["dtype_match"] is False and rd["bitwise_equal"] is False
    empty = torch.empty(0, 2, dtype=torch.bfloat16)
    assert raw_bitwise_equal(empty, empty.clone())
    em = raw_mismatch_stats(empty, empty.clone())
    assert em["bitwise_equal"] and em["mismatched_elements"] == 0


def test_device_mismatch_returns_clean_mismatch_without_error():
    cpu = torch.zeros(2, dtype=torch.float32)
    meta = torch.zeros(2, dtype=torch.float32, device="meta")
    assert raw_bitwise_equal(cpu, meta) is False
    assert raw_bitwise_equal(meta, cpu) is False
    stats = raw_mismatch_stats(cpu, meta)
    assert stats["shape_match"] is True and stats["dtype_match"] is True
    assert stats["bitwise_equal"] is False
    assert stats["mismatched_elements"] is None and stats["first_flat_index"] is None
    assert stats["total_elements"] == 2
    for metrics in (metric_stats(cpu, meta), metric_fields(meta, cpu)):
        assert metrics["shape_match"] is True and metrics["dtype_match"] is True
        assert metrics["max_abs_diff"] is None
        assert metrics["max_rel_diff"] is None
        assert metrics["max_ulp_distance"] is None
        assert metrics["finite_pairs"] is None
        assert metrics["mismatched_nonfinite_elements"] is None
        assert metrics["nonfinite_bitwise_equal"] is None
    assert within_tolerance(cpu, meta, atol=1.0, rtol=1.0) is False
    assert within_tolerance(meta, cpu, atol=1.0, rtol=1.0) is False
    passed, budget = within_dtype_budget(cpu, meta)
    assert passed is False and budget == {"dtype": "float32", "atol": 1e-5, "rtol": 1e-4}


def test_metric_stats_ulp_and_nonfinite():
    ref = torch.tensor([0.0, -0.0, float("inf"), float("nan"), 1.0], dtype=torch.float32)
    obs = torch.tensor([-0.0, 0.0, float("inf"), float("nan"), 1.0], dtype=torch.float32)
    bits = obs.view(torch.int32)
    bits[3] = bits[3] ^ 1
    stats = metric_stats(obs, ref)
    assert stats["finite_pairs"] == 3
    assert stats["mismatched_nonfinite_elements"] == 1
    assert stats["nonfinite_bitwise_equal"] is False
    assert stats["max_abs_diff"] is not None
    assert stats["max_ulp_distance"] == 1
    # BF16/FP16 signed-zero ULP distance is 1.
    for dtype in (torch.float16, torch.bfloat16):
        s = metric_stats(torch.tensor([-0.0], dtype=dtype), torch.tensor([0.0], dtype=dtype))
        assert s["max_ulp_distance"] == 1
    empty = torch.empty(0, dtype=torch.float32)
    s = metric_stats(empty, empty.clone())
    assert s["finite_pairs"] == 0 and s["max_abs_diff"] is None
    assert s["nonfinite_bitwise_equal"] is True
    # Non-floating and mismatch cases expose None metrics.
    ints = torch.tensor([1, 2], dtype=torch.int32)
    s = metric_stats(ints, ints.clone())
    assert s["shape_match"] and s["dtype_match"]
    assert s["max_abs_diff"] is None and s["finite_pairs"] is None
    s = metric_stats(torch.zeros(2), torch.zeros(3))
    assert s["shape_match"] is False and s["dtype_match"] is True
    assert s["max_abs_diff"] is None
    fields = metric_fields(torch.ones(2), torch.ones(2))
    assert set(fields) == {
        "shape_match",
        "dtype_match",
        "max_abs_diff",
        "max_rel_diff",
        "max_ulp_distance",
        "finite_pairs",
        "mismatched_nonfinite_elements",
        "nonfinite_bitwise_equal",
    }


def test_within_tolerance_and_budget_truth_table():
    ref = torch.tensor([1.0, 2.0], dtype=torch.float32)
    obs = torch.tensor([1.0 + 5e-6, 2.0], dtype=torch.float32)
    assert within_tolerance(obs, ref, atol=1e-5, rtol=1e-4)
    assert not within_tolerance(obs, ref, atol=1e-7, rtol=1e-7)
    # Elementwise rtol scales per element.
    mixed_ref = torch.tensor([1.0, 100.0], dtype=torch.float32)
    mixed_obs = torch.tensor([1.0 + 5e-5, 100.0 + 5e-3], dtype=torch.float32)
    assert within_tolerance(mixed_obs, mixed_ref, atol=1e-6, rtol=1e-4)
    assert not within_tolerance(mixed_obs, mixed_ref, atol=1e-6, rtol=1e-5)
    # Non-finite gating
    nan_ref = torch.tensor([float("nan"), 1.0])
    nan_obs = nan_ref.clone()
    assert within_tolerance(nan_obs, nan_ref, atol=0.0, rtol=0.0)
    nan_obs.view(torch.int32)[0] ^= 1
    assert not within_tolerance(nan_obs, nan_ref, atol=1.0, rtol=1.0)
    # Zero finite pairs vacuous for elementwise check
    only_inf = torch.tensor([float("inf"), float("-inf")])
    assert within_tolerance(only_inf, only_inf.clone(), atol=0.0, rtol=0.0)
    # bool/invalid tolerances rejected
    for bad in (-1.0, float("nan"), True, "x"):
        with pytest.raises(ValueError):
            within_tolerance(obs, ref, atol=bad, rtol=1e-4)  # type: ignore[arg-type]
    # Shape/dtype mismatch false; non-floating false.
    assert not within_tolerance(torch.zeros(2), torch.zeros(3), atol=1.0, rtol=1.0)
    assert not within_tolerance(
        torch.ones(2, dtype=torch.float64), torch.ones(2), atol=1.0, rtol=1.0
    )
    ints = torch.tensor([1, 2], dtype=torch.int32)
    assert not within_tolerance(ints, ints.clone(), atol=1.0, rtol=1.0)
    passed, budget = within_dtype_budget(obs, ref)
    assert passed is True and budget == {"dtype": "float32", "atol": 1e-5, "rtol": 1e-4}
    passed, budget = within_dtype_budget(ref, torch.ones(2, dtype=torch.bfloat16))
    assert passed is False and budget["dtype"] == "bfloat16"
    passed, budget = within_dtype_budget(ints, ints.clone())
    assert passed is False and budget == {"dtype": "int32", "atol": None, "rtol": None}
    passed, budget = within_dtype_budget(torch.zeros(1), torch.zeros(2))
    assert passed is False and budget == {"dtype": "float32", "atol": 1e-5, "rtol": 1e-4}


def test_json_safe_and_thread_context():
    value = {
        "a": (1, 2),
        "b": torch.Size([3, 4]),
        "dtype": torch.bfloat16,
        "nan": float("nan"),
        "inf": float("inf"),
        "nested": [{"x": 1.0}],
    }
    safe = json_safe(value)
    assert safe["a"] == [1, 2]
    assert safe["b"] == [3, 4]
    assert safe["dtype"] == "bfloat16"
    assert safe["nan"] is None and safe["inf"] is None
    json.dumps(safe)
    with pytest.raises(TypeError):
        json_safe({1: "bad"})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        json_safe(object())
    assert dtype_name(torch.float16) == "float16"
    previous = torch.get_num_threads()
    with single_thread_context() as old:
        assert old == previous
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == previous
