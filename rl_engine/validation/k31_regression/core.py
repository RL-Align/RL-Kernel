# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Cell bookkeeping and the bitwise comparator shared by the batch/chunk/graph regression matrix."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import torch

from rl_engine.ops.validation.bitwise_row_diff import bitwise_row_diff
from rl_engine.validation.k31_regression.reference import ULP_NAN, WORD_FORMATS

VARIANTS = (
    "V1_insert",
    "V2_reorder",
    "V3_prefill_decode",
    "V4_chunk",
    "V5_packing",
    "V6_cuda_graph",
    "V7_padding",
    "V8_cache_mutation",
)

VARIANT_TITLES = {
    "V1_insert": "batch-row insert",
    "V2_reorder": "batch-row reorder",
    "V3_prefill_decode": "prefill vs decode",
    "V4_chunk": "chunk size",
    "V5_packing": "packing / unpacking",
    "V6_cuda_graph": "CUDA graph",
    "V7_padding": "padding",
    "V8_cache_mutation": "cache mutation",
}


class NotApplicable(Exception):
    """Raised by a cell that does not apply to an op; the message is the reason."""


@dataclass
class CellResult:
    """One (op, variant) cell. ``first_divergence`` is ``(tensor, row, col)`` in the ``[R, N]``
    view of the first differing tensor (N = last dimension)."""

    op: str
    variant: str
    status: str  # bitwise | drift | n/a | erro
    bitwise_equal: bool | None = None
    n_diff: int = 0
    n_elements: int = 0
    n_comparisons: int = 0
    first_divergence: dict[str, Any] | None = None
    max_ulp: int = 0
    max_abs: float = 0.0
    note: str = ""
    seconds: float = 0.0
    control: bool = False  # negative control: divergence is the expected outcome
    expect: str = "bitwise"  # bitwise | detect | info

    @property
    def ok(self) -> bool:
        """Strict cells must be bitwise; controls with ``expect='detect'`` must drift."""
        if self.status in ("error",):
            return False
        if self.status == "n/a":
            return True
        if self.expect == "detect":
            return self.status == "drift"
        if self.expect == "info":
            return True
        return self.status == "bitwise"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ok"] = self.ok
        d["max_ulp_is_nan_sentinel"] = self.max_ulp == ULP_NAN
        return d


class Comparator:
    """Accumulates bitwise comparisons (``bitwise_row_diff``) into one cell."""

    def __init__(self, impl: str = "cuda") -> None:
        self.impl = impl
        self.n_diff = 0
        self.n_elements = 0
        self.n_comparisons = 0
        self.max_ulp = 0
        self.max_abs = 0.0
        self.first: dict[str, Any] | None = None
        self.notes: list[str] = []

    def compare(self, name: str, got: torch.Tensor, ref: torch.Tensor) -> bool:
        """Compare ``got`` with ``ref`` bitwise; returns True when identical."""
        if got.shape != ref.shape or got.dtype != ref.dtype:
            self.n_comparisons += 1
            self.n_diff += max(got.numel(), ref.numel(), 1)
            self.n_elements += max(got.numel(), ref.numel(), 1)
            self.max_ulp = ULP_NAN
            if self.first is None:
                self.first = {"tensor": name, "row": 0, "col": 0, "why": "shape/dtype mismatch"}
            self.notes.append(
                f"{name}: {tuple(got.shape)}/{got.dtype} vs {tuple(ref.shape)}/{ref.dtype}"
            )
            return False
        rd = bitwise_row_diff(got, ref, impl=self.impl)
        self.n_comparisons += 1
        self.n_elements += got.numel()
        if rd.equal:
            return True
        self.n_diff += rd.total_count
        self.max_ulp = max(self.max_ulp, rd.global_max_ulp)
        if self.first is None:
            row, col = rd.first_divergence()  # type: ignore[misc]
            self.first = {"tensor": name, "row": row, "col": col}
        word = WORD_FORMATS[got.dtype].word
        mask = got.contiguous().view(word) != ref.contiguous().view(word)
        diff = (got.contiguous().double() - ref.contiguous().double()).abs()
        diff = torch.where(torch.isnan(diff), torch.full_like(diff, float("inf")), diff)
        self.max_abs = max(self.max_abs, float(diff[mask].max()) if bool(mask.any()) else 0.0)
        return False

    def compare_dicts(self, prefix: str, got: dict, ref: dict) -> None:
        if not ref or got.keys() != ref.keys():
            raise ValueError(f"{prefix}expected identical, nonempty output keys")
        for key in ref:
            self.compare(f"{prefix}{key}", got[key], ref[key])

    def result(self, op: str, variant: str, *, expect: str = "bitwise", control: bool = False,
               note: str = "") -> CellResult:  # fmt: skip
        if not self.n_comparisons:
            raise ValueError("no comparisons recorded")
        status = "bitwise" if self.n_diff == 0 else "drift"
        notes = "; ".join(([note] if note else []) + self.notes[:3])
        return CellResult(
            op=op, variant=variant, status=status, bitwise_equal=self.n_diff == 0,
            n_diff=self.n_diff, n_elements=self.n_elements, n_comparisons=self.n_comparisons,
            first_divergence=self.first, max_ulp=self.max_ulp, max_abs=self.max_abs, note=notes,
            control=control, expect=expect,
        )  # fmt: skip


CellFn = Callable[[Comparator], str | None]


def run_cell(op: str, variant: str, fn: CellFn, *, impl: str = "cuda", expect: str = "bitwise",
             control: bool = False) -> CellResult:  # fmt: skip
    """Run one cell; ``fn(cmp)`` does the comparisons and may return a note."""
    t0 = time.perf_counter()
    cmp = Comparator(impl)
    try:
        note = fn(cmp) or ""
        res = cmp.result(op, variant, expect=expect, control=control, note=note)
    except NotApplicable as exc:
        res = CellResult(op=op, variant=variant, status="n/a", note=str(exc), control=control,
                         expect=expect)  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - the matrix reports it as an error cell
        res = CellResult(
            op=op, variant=variant, status="error",
            note=f"{type(exc).__name__}: {exc}", control=control, expect=expect,
        )  # fmt: skip
    torch.cuda.synchronize()
    res.seconds = time.perf_counter() - t0
    return res


def na_cell(op: str, variant: str, reason: str) -> CellResult:
    return CellResult(op=op, variant=variant, status="n/a", note=reason)


def gen(seed: int, device="cuda") -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


@dataclass
class MatrixReport:
    device: str
    size: str
    cells: list[CellResult] = field(default_factory=list)
    controls: list[CellResult] = field(default_factory=list)
    info: list[CellResult] = field(default_factory=list)

    def strict_ok(self) -> bool:
        return any(c.status != "n/a" for c in self.cells) and all(c.ok for c in self.cells)

    def controls_detected(self) -> bool:
        return all(c.ok for c in self.controls)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "size": self.size,
            "strict_cells": [c.to_dict() for c in self.cells],
            "negative_controls": [c.to_dict() for c in self.controls],
            "informational": [c.to_dict() for c in self.info],
            "all_strict_cells_bitwise": self.strict_ok(),
            "all_controls_detected": self.controls_detected(),
        }
