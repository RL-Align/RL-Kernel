# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared raw-bit, metric and JSON helpers for validation harnesses."""

from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import contextmanager
from enum import Enum
from typing import Any

import torch

_DTYPE_BUDGETS: dict[torch.dtype, tuple[float, float]] = {
    torch.float32: (1e-5, 1e-4),
    torch.float16: (1e-3, 1e-2),
    torch.bfloat16: (1e-3, 1.6e-2),
}
_FLOAT_DTYPES = tuple(_DTYPE_BUDGETS)


def dtype_name(dtype: torch.dtype) -> str:
    """Return the canonical JSON dtype string (no ``torch.`` prefix)."""
    if not isinstance(dtype, torch.dtype):
        raise TypeError(f"expected torch.dtype, got {type(dtype).__name__}")
    return str(dtype).removeprefix("torch.")


def _as_uint8_rows(tensor: torch.Tensor) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"expected torch.Tensor, got {type(tensor).__name__}")
    flat = tensor.detach().contiguous().reshape(-1)
    return flat.view(torch.uint8).reshape(flat.numel(), flat.element_size())


def raw_bitwise_equal(expected: torch.Tensor, observed: torch.Tensor) -> bool:
    """Exact shape, dtype, device and raw-byte equality (NaN payload/signed zero aware)."""
    if not isinstance(expected, torch.Tensor) or not isinstance(observed, torch.Tensor):
        return False
    if (
        expected.shape != observed.shape
        or expected.dtype != observed.dtype
        or expected.device != observed.device
    ):
        return False
    exp_rows = _as_uint8_rows(expected)
    obs_rows = _as_uint8_rows(observed)
    return bool(torch.equal(exp_rows, obs_rows))


def raw_mismatch_stats(expected: torch.Tensor, observed: torch.Tensor) -> dict[str, Any]:
    """Raw byte mismatch statistics; shape, dtype AND device must match for equality."""
    if not isinstance(expected, torch.Tensor) or not isinstance(observed, torch.Tensor):
        raise TypeError("expected and observed must be torch.Tensor")
    shape_match = expected.shape == observed.shape
    dtype_match = expected.dtype == observed.dtype
    device_match = expected.device == observed.device
    base = {
        "expected_shape": list(expected.shape),
        "observed_shape": list(observed.shape),
        "expected_dtype": dtype_name(expected.dtype),
        "observed_dtype": dtype_name(observed.dtype),
        "shape_match": shape_match,
        "dtype_match": dtype_match,
        "total_elements": int(expected.numel()),
    }
    if not (shape_match and dtype_match and device_match):
        return {
            "bitwise_equal": False,
            "mismatched_elements": None,
            "first_flat_index": None,
            **base,
        }
    exp_rows = _as_uint8_rows(expected)
    obs_rows = _as_uint8_rows(observed)
    if exp_rows.shape[0] == 0:
        return {"bitwise_equal": True, "mismatched_elements": 0, "first_flat_index": None, **base}
    mismatched_rows = (exp_rows != obs_rows).any(dim=1)
    mismatch_count = int(mismatched_rows.sum())
    first = int(torch.nonzero(mismatched_rows)[0, 0]) if mismatch_count else None
    return {
        "bitwise_equal": mismatch_count == 0,
        "mismatched_elements": mismatch_count,
        "first_flat_index": first,
        **base,
    }


def _ulp_keys(tensor: torch.Tensor) -> torch.Tensor:
    """Order-preserving signed-magnitude integer keys for FP16/BF16/FP32."""
    if tensor.dtype == torch.float32:
        bits = tensor.contiguous().view(torch.int32).to(torch.int64)
        sign_shift, width = 31, 32
    elif tensor.dtype == torch.float16:
        bits = tensor.contiguous().view(torch.int16).to(torch.int64)
        sign_shift, width = 15, 16
    elif tensor.dtype == torch.bfloat16:
        bits = tensor.contiguous().view(torch.int16).to(torch.int64)
        sign_shift, width = 15, 16
    else:
        raise ValueError(f"unsupported ULP dtype {tensor.dtype}")
    sign_mask = 1 << sign_shift
    magnitude_mask = sign_mask - 1
    magnitude = bits & magnitude_mask
    negative = (bits & sign_mask) != 0
    del width
    # Positive values (including +0) map to [0, 2^sign_shift); negative values
    # map to strictly decreasing negatives with -0 at -1, so |-0 - +0| == 1.
    keys = torch.where(negative, -magnitude - 1, magnitude)
    return keys


def metric_stats(observed: torch.Tensor, reference: torch.Tensor) -> dict[str, Any]:
    """Return shape/dtype flags plus finite-pair and non-finite statistics.

    Shape, dtype, or device mismatches return the flags plus ``None`` metrics.
    """
    if not isinstance(observed, torch.Tensor) or not isinstance(reference, torch.Tensor):
        raise TypeError("observed and reference must be torch.Tensor")
    shape_match = observed.shape == reference.shape
    dtype_match = observed.dtype == reference.dtype
    fields = {
        "shape_match": shape_match,
        "dtype_match": dtype_match,
        "max_abs_diff": None,
        "max_rel_diff": None,
        "max_ulp_distance": None,
        "finite_pairs": None,
        "mismatched_nonfinite_elements": None,
        "nonfinite_bitwise_equal": None,
    }
    if not (shape_match and dtype_match) or observed.device != reference.device:
        return fields
    if observed.dtype not in _FLOAT_DTYPES:
        return fields
    if observed.numel() == 0:
        return {
            **fields,
            "finite_pairs": 0,
            "mismatched_nonfinite_elements": 0,
            "nonfinite_bitwise_equal": True,
        }
    obs_flat = observed.contiguous().reshape(-1)
    ref_flat = reference.contiguous().reshape(-1)
    obs64 = obs_flat.to(torch.float64)
    ref64 = ref_flat.to(torch.float64)
    finite = torch.isfinite(obs_flat) & torch.isfinite(ref_flat)
    finite_pairs = int(finite.sum())
    max_abs = max_rel = max_ulp = None
    if finite_pairs:
        a = obs64[finite]
        b = ref64[finite]
        diff = torch.abs(a - b)
        max_abs = float(diff.max())
        denom = torch.clamp(torch.abs(b), min=1e-6)
        max_rel = float((diff / denom).max())
        ulp = torch.abs(_ulp_keys(obs_flat[finite]) - _ulp_keys(ref_flat[finite]))
        max_ulp = int(ulp.max())
    nonfinite = ~(torch.isfinite(obs_flat) & torch.isfinite(ref_flat))
    mismatched_nonfinite = 0
    if bool(nonfinite.any()):
        obs_rows = _as_uint8_rows(obs_flat)
        ref_rows = _as_uint8_rows(ref_flat)
        mismatched_nonfinite = int(
            ((obs_rows != ref_rows).any(dim=1) & nonfinite.to(obs_rows.device)).sum()
        )
    return {
        **fields,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "max_ulp_distance": max_ulp,
        "finite_pairs": finite_pairs,
        "mismatched_nonfinite_elements": mismatched_nonfinite,
        "nonfinite_bitwise_equal": mismatched_nonfinite == 0,
    }


def metric_fields(observed: torch.Tensor, reference: torch.Tensor) -> dict[str, Any]:
    """The public metric_fields mapping used in report schemas."""
    return metric_stats(observed, reference)


def within_tolerance(
    observed: torch.Tensor, reference: torch.Tensor, *, atol: float, rtol: float
) -> bool:
    """Exact shape/dtype/device, elementwise finite tolerance, non-finite bit gating."""
    for name, value in (("atol", atol), ("rtol", rtol)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a nonnegative finite real number")
        if not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"{name} must be a nonnegative finite real number")
    if not isinstance(observed, torch.Tensor) or not isinstance(reference, torch.Tensor):
        raise TypeError("observed and reference must be torch.Tensor")
    if (
        observed.shape != reference.shape
        or observed.dtype != reference.dtype
        or observed.device != reference.device
    ):
        return False
    if observed.dtype not in _FLOAT_DTYPES:
        return False
    stats = metric_stats(observed, reference)
    if stats["mismatched_nonfinite_elements"]:
        return False
    if stats["finite_pairs"] == 0:
        return True
    obs64 = observed.to(torch.float64)
    ref64 = reference.to(torch.float64)
    finite = torch.isfinite(observed) & torch.isfinite(reference)
    allowed = float(atol) + float(rtol) * torch.abs(ref64[finite])
    return bool(torch.all(torch.abs(obs64[finite] - ref64[finite]) <= allowed))


def within_dtype_budget(
    observed: torch.Tensor, reference: torch.Tensor
) -> tuple[bool, dict[str, Any]]:
    """Return ``(passed, budget)`` using the expected/reference dtype budget."""
    if not isinstance(observed, torch.Tensor) or not isinstance(reference, torch.Tensor):
        raise TypeError("observed and reference must be torch.Tensor")
    ref_dtype = reference.dtype
    name = dtype_name(ref_dtype)
    if (
        ref_dtype in _DTYPE_BUDGETS
        and observed.shape == reference.shape
        and observed.dtype == reference.dtype
    ):
        atol, rtol = _DTYPE_BUDGETS[ref_dtype]
        passed = within_tolerance(observed, reference, atol=atol, rtol=rtol)
        return passed, {"dtype": name, "atol": atol, "rtol": rtol}
    if ref_dtype in _DTYPE_BUDGETS:
        atol, rtol = _DTYPE_BUDGETS[ref_dtype]
        return False, {"dtype": name, "atol": atol, "rtol": rtol}
    return False, {"dtype": name, "atol": None, "rtol": None}


def json_safe(value: Any) -> Any:
    """Recursively convert a report value into strict JSON-compatible objects."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, torch.dtype):
        return dtype_name(value)
    if isinstance(value, Enum):
        return json_safe(value.value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"json_safe requires string mapping keys, got {type(key).__name__}")
            out[key] = json_safe(item)
        return out
    if isinstance(value, (list, tuple, torch.Size)):
        return [json_safe(item) for item in value]
    raise TypeError(f"json_safe cannot encode {type(value).__name__}")


@contextmanager
def single_thread_context():
    """Temporarily force one CPU torch thread and restore the previous count."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield previous
    finally:
        torch.set_num_threads(previous)


__all__ = [
    "dtype_name",
    "json_safe",
    "metric_fields",
    "metric_stats",
    "raw_bitwise_equal",
    "raw_mismatch_stats",
    "single_thread_context",
    "within_dtype_budget",
    "within_tolerance",
]
