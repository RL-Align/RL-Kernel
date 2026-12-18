# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Bit-level tensor comparison helpers shared by the MoE and hybrid-state metrics."""

from __future__ import annotations

from dataclasses import dataclass

import torch

_INT_VIEW = {
    torch.float32: torch.int32,
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float64: torch.int64,
}


def _check_pair(a: torch.Tensor, b: torch.Tensor) -> None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.dtype != b.dtype:
        raise ValueError(f"dtype mismatch: {a.dtype} vs {b.dtype}; compare in the stored dtype")


def bit_equal(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise raw-bit equality; NaN payloads and signed zeros are distinguished."""
    _check_pair(a, b)
    view = _INT_VIEW.get(a.dtype)
    if view is None:
        if a.dtype.is_floating_point:
            raise ValueError(f"unsupported floating dtype {a.dtype}")
        return a == b
    return a.contiguous().view(view) == b.contiguous().view(view)


def ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise distance in units in the last place of the stored dtype (int64).

    Uses the monotone integer mapping of IEEE-754 values, so +0.0 and -0.0 are one
    ULP apart. NaN inputs yield an undefined (large) distance; callers that need NaN
    semantics should check ``torch.isnan`` first.
    """
    _check_pair(a, b)
    view = _INT_VIEW.get(a.dtype)
    if view is None or a.dtype == torch.float64:
        raise ValueError(f"ulp_distance supports FP32, BF16 and FP16, not {a.dtype}")
    bits = torch.iinfo(view).bits
    sign = 1 << (bits - 1)

    def ordered(x: torch.Tensor) -> torch.Tensor:
        raw = x.contiguous().view(view).to(torch.int64)
        # Negative floats have the sign bit set (negative ints); map them below +0.
        return torch.where(raw < 0, -(raw + sign) - 1, raw)

    return (ordered(a) - ordered(b)).abs()


@dataclass(frozen=True)
class TensorDiff:
    """Summary of a pairwise tensor comparison over the selected rows."""

    rows: int
    mismatched_rows: int
    elements: int
    mismatched_elements: int
    max_abs: float
    max_rel_l2: float
    max_ulp: int

    @property
    def bitwise(self) -> bool:
        return self.mismatched_elements == 0

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "rows": self.rows,
            "mismatched_rows": self.mismatched_rows,
            "elements": self.elements,
            "mismatched_elements": self.mismatched_elements,
            "max_abs": self.max_abs,
            "max_rel_l2": self.max_rel_l2,
            "max_ulp": self.max_ulp,
            "bitwise": self.bitwise,
        }


def row_mismatch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Bool per leading-dimension row: true when any element differs bitwise."""
    eq = bit_equal(a, b)
    if eq.ndim == 0:
        return ~eq.reshape(1)
    return ~eq.reshape(eq.shape[0], -1).all(dim=1)


def summarize_diff(reference: torch.Tensor, candidate: torch.Tensor) -> TensorDiff:
    """Compare two tensors row-wise (leading dim = rows) in their stored dtype."""
    _check_pair(reference, candidate)
    rows = int(reference.shape[0]) if reference.ndim else 1
    if reference.numel() == 0:
        return TensorDiff(rows, 0, 0, 0, 0.0, 0.0, 0)
    eq = bit_equal(reference, candidate)
    ref = reference.reshape(rows, -1).double()
    cand = candidate.reshape(rows, -1).double()
    abs_diff = (ref - cand).abs()
    max_abs = float(torch.nan_to_num(abs_diff, nan=float("inf")).max())
    norm = ref.norm(dim=1)
    rel = (ref - cand).norm(dim=1) / torch.where(norm > 0, norm, torch.ones_like(norm))
    max_ulp = 0
    if reference.dtype in (torch.float32, torch.bfloat16, torch.float16):
        finite = torch.isfinite(reference) & torch.isfinite(candidate)
        if bool(finite.any()):
            max_ulp = int(ulp_distance(reference[finite], candidate[finite]).max())
    elif not reference.dtype.is_floating_point:
        max_ulp = int(abs_diff.max())
    return TensorDiff(
        rows=rows,
        mismatched_rows=int((~eq.reshape(rows, -1).all(dim=1)).sum()),
        elements=int(eq.numel()),
        mismatched_elements=int((~eq).sum()),
        max_abs=max_abs,
        max_rel_l2=float(torch.nan_to_num(rel, nan=float("inf")).max()),
        max_ulp=max_ulp,
    )
