# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Per-row bitwise diff of two tensors (profile ``bitwise-row-diff-v1``).

``bitwise_row_diff(a, b)`` compares ``a`` and ``b`` as raw bits over a ``[R, N]`` view (``N`` is
the last dimension, ``R`` the product of the others; 0-d / 1-d tensors are one row) and returns
a :class:`~rl_engine.validation.k31_regression.reference.RowDiff`: first differing column, count
of differing elements and max ULP distance per row plus a global summary. Semantics are defined
by :func:`rl_engine.validation.k31_regression.reference.bitwise_row_diff_golden`; the CUDA
kernel (``impl="cuda"``) is byte-equal to it, integer-only and deterministic. The comparison is
on bits: ``+0`` and ``-0`` differ, NaNs of equal payload are equal.

Fail closed: shape, dtype or device mismatches, unsupported dtypes and unknown ``impl`` raise
``ValueError``; there is no silent fallback from ``cuda`` to ``torch``.
"""

from __future__ import annotations

import torch

from rl_engine.validation.k31_regression.reference import (
    WORD_FORMATS,
    RowDiff,
    bitwise_row_diff_golden,
)

__all__ = ["BITWISE_ROW_DIFF_IMPLS", "BITWISE_ROW_DIFF_PROFILE", "bitwise_row_diff"]

BITWISE_ROW_DIFF_PROFILE = "bitwise-row-diff-v1"
BITWISE_ROW_DIFF_IMPLS = ("cuda", "torch")


def _row_view(t: torch.Tensor) -> torch.Tensor:
    """``[R, N]`` contiguous word view of ``t`` (copies only if ``t`` is not viewable)."""
    fmt = WORD_FORMATS[t.dtype]
    if t.dim() == 0:
        rows, cols = 1, 1
    else:
        cols = t.shape[-1]
        rows = t.numel() // cols if cols else int(torch.Size(t.shape[:-1]).numel())
    t = t.reshape(rows, cols).contiguous()
    return t.view(fmt.word)


def bitwise_row_diff(a: torch.Tensor, b: torch.Tensor, *, impl: str = "cuda") -> RowDiff:
    """Compare ``a`` and ``b`` bitwise per row; see the module docstring."""
    if impl not in BITWISE_ROW_DIFF_IMPLS:
        raise ValueError(f"impl must be one of {BITWISE_ROW_DIFF_IMPLS}, got {impl!r}")
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        raise ValueError("bitwise_row_diff compares two tensors")
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.dtype != b.dtype:
        raise ValueError(f"dtype mismatch: {a.dtype} vs {b.dtype}")
    if a.device != b.device:
        raise ValueError(f"device mismatch: {a.device} vs {b.device}")
    if a.dtype not in WORD_FORMATS:
        raise ValueError(
            f"unsupported dtype {a.dtype}; expected one of {sorted(map(str, WORD_FORMATS))}"
        )
    if a.layout != torch.strided or b.layout != torch.strided:
        raise ValueError("only strided tensors are supported")
    fmt = WORD_FORMATS[a.dtype]
    wa, wb = _row_view(a), _row_view(b)
    if impl == "torch":
        return bitwise_row_diff_golden(wa, wb, fmt)
    if not a.is_cuda or torch.version.hip is not None:
        raise ValueError("impl='cuda' needs CUDA tensors on an NVIDIA build; use impl='torch'")
    from rl_engine.backends.extension import _C

    if _C is None or not hasattr(_C, "bitwise_row_diff"):
        raise ValueError("rl_engine._C was built without bitwise_row_diff; use impl='torch'")
    return RowDiff(*_C.bitwise_row_diff(wa, wb, fmt.inf_abs))
