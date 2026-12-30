# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The H3 grid's base projections on quack's GEMM where it gives the same bytes
(``h3-base-gemm-v1``).

The grid's base GEMMs take BF16 operands and accumulate in FP32: Q/K/V on ``h3-projection-gemm-v1``
(``h3_projection.gemm``, 128 x 128 x 64 tiles) and gate/up, O, down on the rows' fixed launch
(``fixed_fp32_gemm``, 64 x 64 x 32). On SM100 both give the same bytes as quack's CuTe-DSL GEMM
(``quack.gemm_interface.gemm``, ``tuned=False``, ``split_k=1``) at every shape, stride, transpose
and output dtype checked (``tests/models/minimax_h3/test_h3_base_gemm.py``): each output element is
the FP32 sum of the exact BF16 products in ascending ``K`` order, whatever the tile. quack runs them
3-3.7x faster at the grid's shapes (RFC #420 ``cuda_perf_closeout``, step 3).

So ``gemm`` / ``projection`` run quack when it applies and the Triton launch otherwise, and the
choice changes no byte. quack applies when the backend is ``quack`` (see ``backend``), no bias is
added, and both operands are 2-D with one unit stride, the other stride a multiple of 8 elements and
a 16-byte aligned start (quack's TMA layout); otherwise the Triton launch runs.

``RL_KERNEL_H3_BASE_GEMM``: ``auto`` (default: quack on SM100 when it imports, else Triton),
``quack`` (refuse to run without it) or ``triton`` (never quack). ``auto`` leaves other
architectures on Triton until the same-bytes check has run there.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import fixed_fp32_gemm as fx
from rl_engine.backends.shared.triton.gemm import h3_projection as g

CONTRACT = "h3-base-gemm-v1"
ENV = "RL_KERNEL_H3_BASE_GEMM"
CHOICES = ("auto", "quack", "triton")
AUTO_CAPABILITIES = ((10, 0),)  # architectures where the same-bytes check has passed


def _quack_gemm():
    from quack.gemm_interface import gemm

    return gemm


@functools.lru_cache(maxsize=None)
def _resolve(choice: str, capability: tuple[int, int]) -> str:
    if choice not in CHOICES:
        raise ValueError(f"{ENV}={choice!r}; expected one of {CHOICES}")
    if choice == "triton":
        return "triton"
    try:
        _quack_gemm()
    except ImportError as e:
        if choice == "quack":
            raise RuntimeError(f"{ENV}=quack but quack is not importable: {e}") from e
        return "triton"
    if choice == "auto" and capability not in AUTO_CAPABILITIES:
        return "triton"
    return "quack"


@functools.lru_cache(maxsize=None)
def _capability(index: int) -> tuple[int, int]:
    """Device ``index``'s compute capability (a device property: it never changes)."""

    major, minor = torch.cuda.get_device_capability(index)
    return major, minor


def _backend_at(index: int) -> str:
    """``backend`` of CUDA device ``index``, without a device-properties query per call."""

    return _resolve(os.environ.get(ENV, "auto"), _capability(index))


def backend(device: torch.device | int | str | None = None) -> str:
    """``quack`` or ``triton`` for ``device`` (default: the current CUDA device)."""

    index = device if isinstance(device, int) else None
    if device is not None and index is None:
        index = torch.device(device).index
    return _backend_at(torch.cuda.current_device() if index is None else index)


def _tma_layout(t: torch.Tensor) -> bool:
    if t.dim() != 2 or t.data_ptr() % 16:
        return False
    s0, s1 = t.stride()
    return (s1 == 1 and s0 % 8 == 0) or (s0 == 1 and s1 % 8 == 0)


def _quack_applies(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> bool:
    return (
        a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and out_dtype in (torch.bfloat16, torch.float32)
        and a.is_cuda
        and a.device == b.device
        and a.shape[0] > 0
        and a.shape[1] > 0
        and b.shape[1] > 0
        and _tma_layout(a)
        and _tma_layout(b)
        and _backend_at(a.device.index) == "quack"
    )


def _run(a, b, out_dtype, a_t, b_t, fallback, **extra):
    if extra.get("bias") is None:
        a2, b2 = (a.t() if a_t else a), (b.t() if b_t else b)
        out = out_dtype or (torch.bfloat16 if a.dtype == torch.bfloat16 else a.dtype)
        if a2.shape[1:] == b2.shape[:1] and _quack_applies(a2, b2, out):
            index = a.device.index
            if index == torch.cuda.current_device():  # the common case: no device switch
                return _quack_gemm()(a2, b2, out_dtype=out, tuned=False, split_k=1)
            with torch.cuda.device(index):
                return _quack_gemm()(a2, b2, out_dtype=out, tuned=False, split_k=1)
    return fallback(a, b, out_dtype=out_dtype, a_t=a_t, b_t=b_t, **extra)


def gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    a_t: bool = False,
    b_t: bool = False,
) -> torch.Tensor:
    """``fixed_fp32_gemm.gemm`` (same arguments, same bytes), on quack where it applies."""

    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError(f"the H3 GEMM rows take BF16 operands, got {a.dtype} and {b.dtype}")
    return _run(a, b, out_dtype, a_t, b_t, fx.gemm)


BATCHED_UNITS = True  # unit_gemms runs one batched launch (False: the caller's loop, for A/B)


def unit_gemms(
    x: torch.Tensor, w: torch.Tensor, units: int, *, b_t: bool = True
) -> torch.Tensor | None:
    """The ``units`` K-units of ``x @ w.T`` as one batched quack launch, or ``None``.

    ``x (T, K)`` and ``w (N, K)`` (``b_t=False``: ``w (K, N)``, as a column-parallel ``dX``
    takes the weight) are BF16 with unit last strides; unit ``i`` is ``K/units`` columns of ``x``
    and the same columns (rows) of ``w``. Returns ``(units, T, N)`` FP32 whose slice ``i`` is
    ``gemm(x[:, unit i], w[:, unit i], b_t=True, out_dtype=torch.float32)`` (``b_t=False``:
    ``gemm(x[:, unit i], w[unit i], out_dtype=torch.float32)``) bit for bit:
    quack sums each element's exact BF16 products in ascending ``K`` order whatever the
    tile, and each batch is its own unit. The batch dimension is a strided view of the
    operands (no copy). ``None`` when quack does not apply to the units (the caller then
    runs one ``gemm`` per unit, the same bytes), e.g. a unit width that would misalign a
    unit's start for TMA.
    """

    if not BATCHED_UNITS or units < 2 or x.dim() != 2 or w.dim() != 2:
        return None
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        return None
    if x.shape[1] != (w.shape[1] if b_t else w.shape[0]):
        return None
    width = x.shape[1] // units
    if width * units != x.shape[1] or width % 8 or x.stride(1) != 1 or w.stride(1) != 1:
        return None
    a = x.as_strided((units, x.shape[0], width), (width, x.stride(0), 1))
    if b_t:
        b = w.as_strided((units, width, w.shape[0]), (width, 1, w.stride(0)))
    else:
        b = w.as_strided((units, width, w.shape[1]), (width * w.stride(0), w.stride(0), 1))
    if not _quack_applies(a[0], b[0], torch.float32):
        return None  # every unit has unit 0's layout: starts 16 bytes apart (width % 8 == 0)
    index = x.device.index
    if index == torch.cuda.current_device():
        return _quack_gemm()(a, b, out_dtype=torch.float32, tuned=False, split_k=1)
    with torch.cuda.device(index):
        return _quack_gemm()(a, b, out_dtype=torch.float32, tuned=False, split_k=1)


def projection(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    a_t: bool = False,
    b_t: bool = False,
) -> torch.Tensor:
    """``h3_projection.gemm`` (same arguments, same bytes), on quack for BF16 operands without
    a bias where it applies; FP32 operands always take ``h3_projection.gemm``."""

    return _run(a, b, out_dtype, a_t, b_t, g.gemm, bias=bias)


def readback(device: torch.device | None = None) -> dict[str, Any]:
    """Which backend the grid's base GEMMs run on, for the grid report."""

    name = backend(device)
    version = None
    if name == "quack":
        import importlib.metadata

        try:
            version = importlib.metadata.version("quack-kernels")
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
    return {
        "contract": CONTRACT,
        "backend": name,
        "setting": os.environ.get(ENV, "auto"),
        "quack_version": version,
    }
