# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA row-invariant BF16 linear for MAGI-2 RFC #1654 row 09.

Contract ``magi2-row-invariant-linear-v1``:
- One weight ``[N, K]`` or three per-modality weights ``[3, N, K]`` (video=0,
  audio=1, text=2) with a 1-D ``modality_ids`` tensor.  Weights use the native
  checkpoint layout (out, in); forward computes ``out = x @ W.T`` with no bias.
- Inputs are contiguous 2-D BF16; ``out_dtype`` is BF16 (default) or FP32 (used
  by Preview's ``down_proj`` boundary).  Outputs, ``dx``, and ``dW`` round once
  at the boundary; incoming ``grad_y`` is rounded to BF16 before both backward
  GEMMs; ``dW`` is returned in the weight dtype (BF16).
- The strict path always runs the fixed-order ``_bf16_det_gemm_kernel`` from
  the shared MAGI-2 Triton module: ``BLOCK_M=128, BLOCK_N=128, BLOCK_K=32``,
  FP32 accumulation in ascending K order, masked tail, no split-K, no atomics,
  no autotune, and no cuBLAS.  Every output row depends only on its own ``x``
  row and its modality weight, so the token's bits are invariant to the token
  count.
- Three-weight calls group by modality with a stable argsort, run the same
  kernel per group, and scatter back with ``index_copy``.  A token only reads
  its own modality weight; absent modalities produce zero ``dW``; modifying or
  reordering other modalities' tokens never changes a modality's ``dW``.
  ``dW`` reduces over the modality's tokens in stable logical order, so it is
  deterministic across repeated runs but is not expected to be equal across
  token-count changes.
- ``det_linear_no_bias_*`` is the single linear implementation used by the
  Preview ``_DetLinearNoBiasFn`` forwarding bridge.  Preview resolves its own
  legacy backend (``triton`` or explicit/auto ``quack``); the strict row 09 API
  never enables QuACK and never falls back to cuBLAS.  The legacy QuACK call
  passes a pinned per-architecture ``GemmConfig`` with ``split_k=1`` and
  ``tuned=False`` so it cannot invoke ``nvMatmulHeuristics`` per token count.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from rl_engine.backends.shared.triton.model_specific.magi2 import modal_dense_swiglu7 as triton_ops
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.model_specific.magi2.row_invariant_linear import (
    MODALITY_AUDIO,
    MODALITY_TEXT,
    MODALITY_VIDEO,
    NUM_MODALITIES,
    ROW09_LINEAR_SHAPES,
    Row09LinearShape,
    RowInvariantLinearInputs,
    assert_same_bits,
    raw_bits,
    raw_bits_equal,
    row_invariant_linear_backward_reference_fp32,
    row_invariant_linear_reference_fp32,
    validate_row_invariant_linear_inputs,
)

CONTRACT = "magi2-row-invariant-linear-v1"
TRITON_KERNEL_ID = "triton._bf16_det_gemm_kernel"
TRITON_KERNEL_PATH = (
    "rl_engine.backends.shared.triton.model_specific.magi2.modal_dense_swiglu7"
    "._bf16_det_gemm_kernel"
)
QUACK_KERNEL_ID = "quack.gemm_interface.gemm"


def _tma_layout(t: torch.Tensor) -> bool:
    if t.dim() != 2 or t.data_ptr() % 16 != 0:
        return False
    s0, s1 = t.stride()
    return (s1 == 1 and s0 % 8 == 0) or (s0 == 1 and s1 % 8 == 0)


def _quack_gemm_fixed_config(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype):
    """Run QuACK with a fixed per-arch config (no per-M heuristic selection)."""
    try:
        from quack.gemm_interface import default_config
        from quack.gemm_interface import gemm as quack_gemm
    except ImportError as exc:  # pragma: no cover - depends on optional QuACK install
        raise RuntimeError(
            "row_invariant_linear: the legacy Preview QuACK path was selected but "
            f"quack is not importable: {exc}"
        ) from exc
    config = default_config(a.device)
    with torch.cuda.device(a.device):
        return quack_gemm(
            a,
            b,
            out_dtype=out_dtype,
            tuned=False,
            split_k=1,
            config=config,
        )


def _det_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    a_t: bool = False,
    b_t: bool = False,
    impl: str = "triton",
) -> tuple[torch.Tensor, str]:
    """Deterministic BF16 GEMM used for forward, dX, and dW."""
    if impl not in ("triton", "quack"):
        raise ValueError(
            f"row_invariant_linear: unknown backend {impl!r}; expected 'triton' or 'quack'"
        )
    if impl == "quack":
        a2 = a.t() if a_t else a
        b2 = b.t() if b_t else b
        if (
            a2.dtype == torch.bfloat16
            and b2.dtype == torch.bfloat16
            and out_dtype in (torch.bfloat16, torch.float32)
            and a2.shape[0] > 0
            and a2.shape[1] > 0
            and b2.shape[1] > 0
            and _tma_layout(a2)
            and _tma_layout(b2)
        ):
            out = _quack_gemm_fixed_config(a2, b2, out_dtype)
            return out, QUACK_KERNEL_ID
        # Legacy Preview behavior: fall back to the fixed Triton kernel when the
        # operand layout is not eligible for QuACK.
    out = triton_ops.bf16_det_gemm(a, b, out_dtype=out_dtype, a_t=a_t, b_t=b_t)
    return out, TRITON_KERNEL_ID


def det_linear_no_bias_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    impl: str = "triton",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Single-weight forward helper shared with Preview ``_DetLinearNoBiasFn``."""
    x_c = x.detach().contiguous()
    w_c = weight.detach().contiguous()
    y, kernel_id = _det_gemm(x_c, w_c, out_dtype=out_dtype, b_t=True, impl=impl)
    return x_c, w_c, y, kernel_id


def det_linear_no_bias_backward(
    x_c: torch.Tensor,
    w_c: torch.Tensor,
    grad_y: torch.Tensor,
    *,
    x_dtype: torch.dtype,
    w_dtype: torch.dtype,
    needs_x: bool,
    needs_w: bool,
    impl: str = "triton",
) -> tuple[torch.Tensor | None, torch.Tensor | None, list[str]]:
    """Single-weight backward helper shared with Preview ``_DetLinearNoBiasFn``."""
    dy = grad_y.detach().contiguous()
    dy_b = dy if dy.dtype == torch.bfloat16 else dy.to(torch.bfloat16)
    dx = None
    dw = None
    used: list[str] = []
    if needs_x:
        dx, kernel_id = _det_gemm(dy_b, w_c, out_dtype=x_dtype, impl=impl)
        used.append(kernel_id)
    if needs_w:
        dw, kernel_id = _det_gemm(dy_b, x_c, out_dtype=w_dtype, a_t=True, impl=impl)
        used.append(kernel_id)
    return dx, dw, used


def _record_linear_backward(kind: str, used: Sequence[str], *, impl: str) -> None:
    record_backward(
        kind,
        kernel_id=",".join(dict.fromkeys(used)) if used else "none",
        impl=impl,
        family="cuda",
    )


class _RowInvariantLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, out_dtype):
        x_c, w_c, y, _ = det_linear_no_bias_forward(x, weight, out_dtype=out_dtype, impl="triton")
        ctx.save_for_backward(x_c, w_c)
        ctx.x_dtype = x_c.dtype
        ctx.w_dtype = w_c.dtype
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_c, w_c = ctx.saved_tensors
        dx, dw, used = det_linear_no_bias_backward(
            x_c,
            w_c,
            grad_y,
            x_dtype=ctx.x_dtype,
            w_dtype=ctx.w_dtype,
            needs_x=ctx.needs_input_grad[0],
            needs_w=ctx.needs_input_grad[1],
            impl="triton",
        )
        _record_linear_backward(
            "row_invariant_linear", used, impl="triton_det_bf16_fp32_accum_linear_bwd"
        )
        return dx, dw, None


class _RowInvariantModalLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, modality_ids, out_dtype):
        x_c = x.detach().contiguous()
        w_c = weights.detach().contiguous()
        ids = modality_ids.detach().contiguous()
        t_len = int(x_c.shape[0])
        out_features = int(w_c.shape[1])

        if t_len == 0:
            y = torch.empty((0, out_features), device=x_c.device, dtype=out_dtype)
            order = torch.empty((0,), device=ids.device, dtype=torch.int64)
            counts = [0] * NUM_MODALITIES
        else:
            order = torch.argsort(ids.to(torch.int64), stable=True)
            sorted_x = x_c.index_select(0, order)
            counts = torch.bincount(ids.to(torch.int64), minlength=NUM_MODALITIES).tolist()
            chunks: list[torch.Tensor] = []
            offset = 0
            for m in range(NUM_MODALITIES):
                cnt = int(counts[m])
                if cnt == 0:
                    continue
                xm = sorted_x[offset : offset + cnt]
                ym, _ = _det_gemm(xm, w_c[m], out_dtype=out_dtype, b_t=True, impl="triton")
                chunks.append(ym)
                offset += cnt
            y_sorted = (
                torch.cat(chunks, dim=0)
                if chunks
                else torch.empty((0, out_features), device=x_c.device, dtype=out_dtype)
            )
            y = torch.empty_like(y_sorted).index_copy(0, order, y_sorted)

        ctx.save_for_backward(x_c, w_c, order)
        ctx.counts = counts
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_c, w_c, order = ctx.saved_tensors
        counts = ctx.counts
        t_len = int(x_c.shape[0])
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])

        dy = grad_y.detach().contiguous()
        dy_b = dy if dy.dtype == torch.bfloat16 else dy.to(torch.bfloat16)
        dx = None
        dw = None
        used: list[str] = []

        if t_len == 0:
            if need_x:
                dx = torch.empty((0, x_c.shape[1]), device=x_c.device, dtype=x_c.dtype)
            if need_w:
                dw = torch.zeros(w_c.shape, device=w_c.device, dtype=w_c.dtype)
        else:
            dy_sorted = dy_b.index_select(0, order)
            dx_sorted = (
                torch.empty((t_len, x_c.shape[1]), device=x_c.device, dtype=x_c.dtype)
                if need_x
                else None
            )
            x_sorted = x_c.index_select(0, order) if need_w else None
            if need_w:
                dw = torch.zeros(w_c.shape, device=w_c.device, dtype=w_c.dtype)
            offset = 0
            for m in range(NUM_MODALITIES):
                cnt = int(counts[m])
                if cnt == 0:
                    continue
                sl = slice(offset, offset + cnt)
                if need_x:
                    assert dx_sorted is not None
                    dx_m, kernel_id = _det_gemm(
                        dy_sorted[sl], w_c[m], out_dtype=x_c.dtype, impl="triton"
                    )
                    dx_sorted[sl] = dx_m
                    used.append(kernel_id)
                if need_w:
                    assert x_sorted is not None and dw is not None
                    dw_m, kernel_id = _det_gemm(
                        dy_sorted[sl],
                        x_sorted[sl],
                        out_dtype=w_c.dtype,
                        a_t=True,
                        impl="triton",
                    )
                    dw[m] = dw_m
                    used.append(kernel_id)
                offset += cnt
            if need_x:
                assert dx_sorted is not None
                dx = torch.empty_like(dx_sorted).index_copy(0, order, dx_sorted)

        _record_linear_backward(
            "row_invariant_linear",
            used,
            impl="triton_det_bf16_fp32_accum_modal_linear_bwd",
        )
        return dx, dw, None, None


def magi2_row_invariant_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Strict row-invariant BF16 linear (one or three per-modality weights)."""
    spec = validate_row_invariant_linear_inputs(x, weight, modality_ids, out_dtype=out_dtype)
    if not x.is_cuda:
        raise ValueError("magi2_row_invariant_linear requires CUDA tensors")
    if spec.num_weights == 1:
        return _RowInvariantLinearFn.apply(x, weight, spec.out_dtype)
    return _RowInvariantModalLinearFn.apply(x, weight, modality_ids, spec.out_dtype)


row_invariant_linear = magi2_row_invariant_linear


def _normalize_token_counts(token_counts: Sequence[int] | None, t_len: int) -> list[int]:
    if t_len <= 0:
        raise ValueError("row_invariant probe requires at least one token")
    if token_counts is None:
        candidates = sorted({1, 8, 64, 257, 512, 1024, 2048, 2049, t_len, t_len // 2})
        return [c for c in candidates if 1 <= c <= t_len]
    counts = sorted({int(c) for c in token_counts})
    if not counts:
        raise ValueError("token_counts must not be empty")
    if counts[0] <= 0 or counts[-1] > t_len:
        raise ValueError(f"token_counts must be within [1, {t_len}], got {counts}")
    return counts


def scan_row_invariance(
    linear_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    token_counts: Sequence[int] | None = None,
    *,
    probe_rows: Sequence[int] | None = None,
    name: str = "linear_fn",
) -> dict[str, Any]:
    """Scan ``linear_fn(x[:M])`` for raw-bit drift of shared token rows.

    The largest requested token count is the baseline; for every other count
    the shared prefix rows (or ``probe_rows``) are compared in raw bits against
    the baseline.  ``+0.0`` and ``-0.0`` are distinct.
    """
    if not isinstance(x, torch.Tensor) or x.ndim < 1:
        raise ValueError("scan_row_invariance: x must be a tensor with tokens as dim 0")
    t_len = int(x.shape[0])
    counts = _normalize_token_counts(token_counts, t_len)
    baseline_count = counts[-1]
    probe_list = None if probe_rows is None else sorted({int(r) for r in probe_rows})
    if probe_list is not None and probe_list:
        if probe_list[0] < 0 or probe_list[-1] >= baseline_count:
            raise ValueError(f"probe_rows must be within [0, {baseline_count}), got {probe_list}")

    baseline_y = linear_fn(x[:baseline_count]).detach()
    baseline_bits = raw_bits(baseline_y)
    per_count: list[dict[str, Any]] = []
    total_differing_rows = 0

    for token_count in counts:
        if token_count == baseline_count:
            rows_compared = len(probe_list) if probe_list is not None else int(baseline_count)
            per_count.append(
                {
                    "tokens": int(token_count),
                    "rows_compared": int(rows_compared),
                    "differing_rows": 0,
                    "differing_elements": 0,
                }
            )
            continue
        y_m = linear_fn(x[:token_count]).detach()
        if tuple(y_m.shape[1:]) != tuple(baseline_y.shape[1:]):
            raise ValueError(
                "scan_row_invariance: output non-token shape changed from "
                f"{tuple(baseline_y.shape)} to {tuple(y_m.shape)} at M={token_count}"
            )
        if int(y_m.shape[0]) != token_count:
            raise ValueError(
                f"scan_row_invariance: output row count {y_m.shape[0]} != M={token_count}"
            )
        bits_m = raw_bits(y_m)
        if probe_list is None:
            rows = None
        else:
            kept = [r for r in probe_list if r < token_count]
            rows = torch.tensor(kept, dtype=torch.int64, device=bits_m.device) if kept else None
        if probe_list is not None and rows is None:
            per_count.append(
                {
                    "tokens": int(token_count),
                    "rows_compared": 0,
                    "differing_rows": 0,
                    "differing_elements": 0,
                }
            )
            continue
        sel_m = bits_m if rows is None else bits_m.index_select(0, rows)
        sel_b = baseline_bits[:token_count] if rows is None else baseline_bits.index_select(0, rows)
        neq = sel_m != sel_b
        differing_rows = int(neq.reshape(neq.shape[0], -1).any(dim=1).sum().item())
        differing_elements = int(neq.sum().item())
        total_differing_rows += differing_rows
        per_count.append(
            {
                "tokens": int(token_count),
                "rows_compared": int(sel_m.shape[0]),
                "differing_rows": differing_rows,
                "differing_elements": differing_elements,
            }
        )
        del y_m, bits_m

    return {
        "name": name,
        "input_shape": [int(d) for d in x.shape],
        "output_shape": [int(d) for d in baseline_y.shape],
        "token_counts": counts,
        "baseline_tokens": int(baseline_count),
        "probe_rows": probe_list,
        "per_count": per_count,
        "total_differing_rows": int(total_differing_rows),
        "token_dependent": total_differing_rows > 0,
    }


def detect_native_linear_token_dependence(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    token_counts: Sequence[int] | None = None,
    grad_y: torch.Tensor | None = None,
    probe_rows: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Detect native cuBLAS/``torch`` linear results that change with the token count.

    Scans ``F.linear(x, weight)`` and ``torch.mm(x, weight.T)`` (and, when
    ``grad_y`` is supplied, the input-gradient forms ``torch.mm(grad_y, weight)``
    and ``F.linear(grad_y, weight.T)``) across ``token_counts`` and reports raw-bit
    drift of shared token rows.  This is the negative-control harness for the
    row-invariance requirement: on a row-invariant op every count reports 0.
    """
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("detect_native_linear_token_dependence: x and weight must be tensors")
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError(
            "detect_native_linear_token_dependence: x must be (T, K) and weight (N, K), "
            f"got {tuple(x.shape)} and {tuple(weight.shape)}"
        )
    if int(x.shape[1]) != int(weight.shape[1]):
        raise ValueError(
            "detect_native_linear_token_dependence: x and weight K dims differ: "
            f"{x.shape[1]} vs {weight.shape[1]}"
        )
    if x.dtype != weight.dtype:
        raise TypeError(
            "detect_native_linear_token_dependence: x and weight dtypes differ: "
            f"{x.dtype} vs {weight.dtype}"
        )
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("detect_native_linear_token_dependence: x and weight must be contiguous")
    if x.device != weight.device:
        raise ValueError("detect_native_linear_token_dependence: x and weight must share a device")
    if grad_y is not None:
        expected = (int(x.shape[0]), int(weight.shape[0]))
        if not isinstance(grad_y, torch.Tensor):
            raise TypeError("detect_native_linear_token_dependence: grad_y must be a tensor")
        if grad_y.ndim != 2 or tuple(grad_y.shape) != expected:
            raise ValueError(
                f"detect_native_linear_token_dependence: grad_y must be {expected}, "
                f"got {tuple(grad_y.shape)}"
            )
        if grad_y.dtype != x.dtype:
            raise TypeError(
                "detect_native_linear_token_dependence: grad_y dtype must match x, "
                f"got {grad_y.dtype} vs {x.dtype}"
            )
        if grad_y.device != x.device or not grad_y.is_contiguous():
            raise ValueError(
                "detect_native_linear_token_dependence: grad_y must be contiguous on x's device"
            )

    probes: dict[str, dict[str, Any]] = {}
    probes["F.linear"] = scan_row_invariance(
        lambda z: F.linear(z, weight),
        x,
        token_counts,
        probe_rows=probe_rows,
        name="F.linear",
    )
    probes["torch.mm"] = scan_row_invariance(
        lambda z: torch.mm(z, weight.t()),
        x,
        token_counts,
        probe_rows=probe_rows,
        name="torch.mm",
    )
    if grad_y is not None:
        probes["dx.torch.mm"] = scan_row_invariance(
            lambda d: torch.mm(d, weight),
            grad_y,
            token_counts,
            probe_rows=probe_rows,
            name="dx.torch.mm",
        )
        probes["dx.F.linear"] = scan_row_invariance(
            lambda d: F.linear(d, weight.t()),
            grad_y,
            token_counts,
            probe_rows=probe_rows,
            name="dx.F.linear",
        )

    device_name = "cpu"
    if x.is_cuda:
        try:
            device_name = torch.cuda.get_device_name(x.device)
        except Exception:  # pragma: no cover - defensive for exotic devices
            device_name = str(x.device)
    return {
        "device": str(x.device),
        "device_name": device_name,
        "dtype": str(x.dtype).removeprefix("torch."),
        "input_shape": [int(d) for d in x.shape],
        "weight_shape": [int(d) for d in weight.shape],
        "token_counts": probes["F.linear"]["token_counts"],
        "probes": probes,
        "token_dependent": any(p["token_dependent"] for p in probes.values()),
        "max_differing_rows": max(p["total_differing_rows"] for p in probes.values()),
    }


__all__ = [
    "CONTRACT",
    "MODALITY_AUDIO",
    "MODALITY_TEXT",
    "MODALITY_VIDEO",
    "NUM_MODALITIES",
    "QUACK_KERNEL_ID",
    "ROW09_LINEAR_SHAPES",
    "Row09LinearShape",
    "RowInvariantLinearInputs",
    "TRITON_KERNEL_ID",
    "TRITON_KERNEL_PATH",
    "assert_same_bits",
    "det_linear_no_bias_backward",
    "det_linear_no_bias_forward",
    "detect_native_linear_token_dependence",
    "magi2_row_invariant_linear",
    "raw_bits",
    "raw_bits_equal",
    "row_invariant_linear",
    "row_invariant_linear_backward_reference_fp32",
    "row_invariant_linear_reference_fp32",
    "scan_row_invariance",
]
