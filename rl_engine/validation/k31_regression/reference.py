# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch golden of ``bitwise_row_diff`` (profile ``bitwise-row-diff-v1``) and shared helpers.

Semantics (the CUDA kernel in ``csrc/cuda/utils/bitwise_row_diff.cu`` is byte-equal to this):

* both tensors are compared as raw bit patterns per element of a ``[R, N]`` view;
* ``first_col[r]`` is the smallest differing column (``-1`` if the row is identical),
  ``count[r]`` the number of differing columns, ``max_ulp[r]`` the largest ULP distance;
* float ULP distance is ``|key(a) - key(b)|`` with ``key`` the order-preserving unsigned mapping of
  the IEEE bits (negative: ``~bits``, otherwise ``bits | sign``); ``+0`` vs ``-0`` is ULP 1; a
  differing pair with a NaN on either side reports :data:`ULP_NAN` (``INT64_MAX``);
* integer ULP distance is ``|a - b|`` saturated at ``INT64_MAX - 1``;
* the summary is ``[first_row, total_count, global_max_ulp]`` (``first_row = -1`` if identical).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "INT64_MAX",
    "ULP_NAN",
    "WORD_FORMATS",
    "RowDiff",
    "WordFormat",
    "bitwise_row_diff_golden",
]

INT64_MAX = (1 << 63) - 1
ULP_NAN = INT64_MAX


@dataclass(frozen=True)
class WordFormat:
    """How a dtype is viewed as integer words: ``word`` dtype, float ``inf_abs`` (0 = integer)."""

    word: torch.dtype
    inf_abs: int


WORD_FORMATS: dict[torch.dtype, WordFormat] = {
    torch.float32: WordFormat(torch.int32, 0x7F800000),
    torch.bfloat16: WordFormat(torch.int16, 0x7F80),
    torch.float16: WordFormat(torch.int16, 0x7C00),
    torch.float64: WordFormat(torch.int64, 0x7FF0000000000000),
    torch.int32: WordFormat(torch.int32, 0),
    torch.int64: WordFormat(torch.int64, 0),
}


@dataclass
class RowDiff:
    """Result of one comparison: per-row ``[R]`` int64 tensors and the ``[3]`` summary."""

    first_col: torch.Tenso
    count: torch.Tenso
    max_ulp: torch.Tenso
    summary: torch.Tenso

    @property
    def first_row(self) -> int:
        return int(self.summary[0])

    @property
    def total_count(self) -> int:
        return int(self.summary[1])

    @property
    def global_max_ulp(self) -> int:
        return int(self.summary[2])

    @property
    def equal(self) -> bool:
        return self.total_count == 0

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return self.first_col, self.count, self.max_ulp, self.summary

    def first_divergence(self) -> tuple[int, int] | None:
        """``(row, column)`` of the first differing element in row-major order, else ``None``."""
        if self.equal:
            return None
        return self.first_row, int(self.first_col[self.first_row])


def _as_int64_values(words: torch.Tensor, fmt: WordFormat) -> torch.Tensor:
    """Unsigned bit patterns (floats) or signed values (ints) as int64."""
    x = words.to(torch.int64)
    if fmt.inf_abs:
        bits = words.element_size() * 8
        if bits < 64:
            x = x & ((1 << bits) - 1)
    return x


def bitwise_row_diff_golden(
    a_words: torch.Tensor, b_words: torch.Tensor, fmt: WordFormat
) -> RowDiff:
    """Golden over two ``[R, N]`` integer word views (CPU or CUDA), all-integer math."""
    rows, cols = a_words.shape
    dev = a_words.device
    i64 = torch.int64
    if rows == 0 or cols == 0:
        return RowDiff(
            torch.full((rows,), -1, dtype=i64, device=dev),
            torch.zeros(rows, dtype=i64, device=dev),
            torch.zeros(rows, dtype=i64, device=dev),
            torch.tensor([-1, 0, 0], dtype=i64, device=dev),
        )
    diff = a_words != b_words
    x, y = _as_int64_values(a_words, fmt), _as_int64_values(b_words, fmt)
    bits = a_words.element_size() * 8
    if fmt.inf_abs:
        sign = 1 << (bits - 1)
        mag = sign - 1
        nan = ((x & mag) > fmt.inf_abs) | ((y & mag) > fmt.inf_abs)
        if bits < 64:
            full = (1 << bits) - 1
            kx = torch.where((x & sign) != 0, x ^ full, x | sign)
            ky = torch.where((y & sign) != 0, y ^ full, y | sign)
            ulp = (kx - ky).abs()
        else:  # 64-bit keys do not fit a signed word: use the wrapped unsigned difference
            top = torch.tensor(-(1 << 63), dtype=i64, device=dev)  # bit 63 as int64
            kx = torch.where(x < 0, ~x, x | top)
            ky = torch.where(y < 0, ~y, y | top)
            ulp = _unsigned_absdiff(kx ^ top, ky ^ top)  # offset binary keeps the orde
        ulp = torch.where(nan, torch.full_like(ulp, ULP_NAN), ulp)
    else:
        ulp = _unsigned_absdiff(x, y) if bits == 64 else (x - y).abs()
        ulp = ulp.clamp(max=INT64_MAX - 1)
    ulp = torch.where(diff, ulp, torch.zeros_like(ulp))
    col = torch.arange(cols, dtype=i64, device=dev).expand(rows, cols)
    first = torch.where(diff, col, torch.full_like(col, cols)).amin(dim=1)
    first = torch.where(first == cols, torch.full_like(first, -1), first)
    count = diff.sum(dim=1, dtype=i64)
    max_ulp = ulp.amax(dim=1)
    total = count.sum()
    bad = count > 0
    first_row = torch.where(bad, torch.arange(rows, dtype=i64, device=dev), rows).amin()
    first_row = torch.where(first_row == rows, torch.full_like(first_row, -1), first_row)
    summary = torch.stack([first_row, total, max_ulp.amax()])
    return RowDiff(first, count, max_ulp, summary)


def _unsigned_absdiff(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``|x - y|`` of signed int64 values as a saturated non-negative int64 (no overflow)."""
    hi = torch.maximum(x, y)
    lo = torch.minimum(x, y)
    d = hi - lo  # wraps when the true distance is >= 2**63: result < 0
    return torch.where(d < 0, torch.full_like(d, INT64_MAX - 1), d).clamp(max=INT64_MAX - 1)
