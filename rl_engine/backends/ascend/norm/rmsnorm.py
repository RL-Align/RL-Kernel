# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from threading import Lock
from typing import Any

import torch

from rl_engine.utils.logger import logger


def _load_npu_ext() -> Any:
    try:
        from rl_engine import _C_npu as ext
    except ImportError:  # pragma: no cover - Ascend extension not built
        return None
    return ext


_C_npu: Any = _load_npu_ext()
_NPU_EXT_AVAILABLE = _C_npu is not None


def _npu_ext() -> Any:
    """Return the compiled extension, retrying a too-early import.

    Importing ``rl_engine._C_npu`` fails if it runs before ``torch_npu`` has
    loaded the NPU runtime. That failure would otherwise be cached in
    ``_NPU_EXT_AVAILABLE`` for the whole process and silently disable the
    fused path; retry once the module is actually needed.
    """
    global _C_npu, _NPU_EXT_AVAILABLE
    if _C_npu is None:
        ext = _load_npu_ext()
        if ext is not None:
            _C_npu = ext
            _NPU_EXT_AVAILABLE = True
    return _C_npu


def _ascend_supported(x: torch.Tensor) -> bool:
    """Whether the Ascend C forward can run this input directly.

    NPU tensors only, fp32/bf16/fp16 only (mirrors the CUDA kernel's gate).
    """
    return x.device.type == "npu" and x.dtype in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
    )


def _fallback_op():
    """Portable op for inputs the Ascend forward cannot take.

    Triton rejects non-CUDA devices, so on NPU the only fallback is native.
    """
    from rl_engine.reference.norm.rms_norm import NativeRMSNormOp

    return NativeRMSNormOp()


def _fixed_row_sum(values: torch.Tensor) -> torch.Tensor:
    """Sum the last dimension with an explicit adjacent-pair FP32 tree.

    A fixed reduction width passed to torch.sum is insufficient on NPU:
    dispatch can also depend on the number of rows. Each step here is an
    elementwise add; the pairs depend only on the hidden dimension. Carry
    an odd final element unchanged rather than dropping or duplicating it.
    """
    if values.ndim == 0 or values.shape[-1] == 0:
        raise ValueError("row reduction requires a non-empty last dimension")
    partial = values.float()
    while partial.shape[-1] > 1:
        paired = (partial.shape[-1] // 2) * 2
        reduced = partial[..., :paired:2] + partial[..., 1:paired:2]
        if paired != partial.shape[-1]:
            reduced = torch.cat((reduced, partial[..., -1:]), dim=-1)
        partial = reduced
    return partial[..., 0]


def _npu_backward_available() -> bool:
    """Whether the fused Ascend C backward is compiled in."""
    ext = _npu_ext()
    return ext is not None and hasattr(ext, "rmsnorm_ascend_backward")


def _needs_autograd(*tensors: torch.Tensor) -> bool:
    return torch.is_grad_enabled() and any(t.requires_grad for t in tensors)


def _rms_norm_backward_rows(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    grad_out_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm dx and unreduced FP32 dweight rows using forward-saved rstd.

    With y = x * rstd * w and s = sum(dy * w * x, dim=-1):
        dx = rstd * (dy * w) - x * rstd^3 * s / H
        dweight_rows = dy * x * rstd

    Both ordinary and canonical backward use this row-local computation.
    Parameter gradients are reduced by the caller, after all logical rows
    are available in the canonical case.

    On NPU the fused Ascend C kernel computes both outputs in one pass. Its
    per-row dot product reproduces the adjacent-pair FP32 tree over 32-wide
    chunk sums (the `_fixed_row_sum` order) and the elementwise order matches
    the PyTorch formula below, so dx and the FP32 contribution rows are
    bitwise identical to the portable path and invariant to batch layout.
    """
    # The fused kernel requires every operand on the same NPU, one common
    # dtype, and a 1-D fp32 rstd. Check here so mismatched inputs take the
    # portable path instead of raising from the C++ TORCH_CHECKs.
    fused_ready = (
        x_2d.device.type == "npu"
        and x_2d.size(-1) > 0
        and x_2d.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and weight.device == x_2d.device
        and weight.dtype == x_2d.dtype
        and grad_out_2d.device == x_2d.device
        and grad_out_2d.dtype == x_2d.dtype
        and rstd.device == x_2d.device
        and rstd.dim() == 1
        and rstd.numel() == x_2d.size(0)
    )
    if (
        fused_ready
        and _npu_backward_available()
        and not _needs_autograd(x_2d, weight, rstd, grad_out_2d)
    ):
        dx, rows = _C_npu.rmsnorm_ascend_backward(
            x_2d.contiguous(),
            weight.contiguous(),
            rstd.contiguous().float(),
            grad_out_2d.contiguous(),
        )
        return dx, rows

    return _rms_norm_backward_rows_portable(x_2d, weight, rstd, grad_out_2d)


def _rms_norm_backward_rows_portable(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    grad_out_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch row VJP; keeps the autograd graph for double backward."""
    dy_f = grad_out_2d.float()
    x_f = x_2d.float()
    w_f = weight.float()
    rstd_f = rstd.float()

    dyw = dy_f * w_f
    s = _fixed_row_sum(dyw * x_f)
    hidden = x_2d.size(-1)
    dx = rstd_f.unsqueeze(-1) * dyw - x_f * (rstd_f.pow(3) / hidden).unsqueeze(-1) * s.unsqueeze(-1)
    rows = dy_f * x_f * rstd_f.unsqueeze(-1)
    return dx.to(x_2d.dtype), rows


def _rows_to_weight(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Fold fp32 contribution rows into the weight dtype in row order.

    This is the existing baseline formula (`reduce_rows_fp32`: an ordered FP32
    left fold, then one round-to-nearest-even cast), kept unchanged so the
    parameter-gradient contract does not depend on the fused backward.
    """
    from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

    return reduce_rows_fp32(rows).to(weight.dtype)


# Mirrors the dgamma fold plan constants in csrc/ascend/rmsnorm_ascend.asc.
_DG_MAX_BLOCKS = 128
_DG_ALIGN = 16
_DG_ROWS_PER_BATCH = 8
_DG_UB_BYTES = 144 * 1024


def _fold_ub_fits(hidden: int, elem_bytes: int) -> bool:
    blocks = min(max((hidden + _DG_ALIGN - 1) // _DG_ALIGN, 1), _DG_MAX_BLOCKS)
    per_block = (hidden + blocks - 1) // blocks
    per_block = ((per_block + _DG_ALIGN - 1) // _DG_ALIGN) * _DG_ALIGN
    ub = _DG_ROWS_PER_BATCH * per_block * 2 * elem_bytes
    if elem_bytes != 4:
        ub += _DG_ROWS_PER_BATCH * per_block * 2 * 4
    ub += 2 * per_block * 4 + 64
    return ub <= _DG_UB_BYTES


def _fused_backward_ready(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    grad_out_2d: torch.Tensor,
) -> bool:
    """Whether the fused dx+dgamma kernel can run these operands."""
    ext = _npu_ext()
    if ext is None or not hasattr(ext, "rmsnorm_ascend_backward_fused"):
        return False
    elem_bytes = 4 if x_2d.dtype == torch.float32 else 2
    return (
        x_2d.device.type == "npu"
        and x_2d.size(-1) > 0
        and x_2d.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and weight.device == x_2d.device
        and weight.dtype == x_2d.dtype
        and grad_out_2d.device == x_2d.device
        and grad_out_2d.dtype == x_2d.dtype
        and rstd.device == x_2d.device
        and rstd.dim() == 1
        and rstd.numel() == x_2d.size(0)
        # Empty batches exit in the extension before the hidden-dependent fold
        # plan and UB budget validation, so any hidden width is safe at N=0.
        and (x_2d.size(0) == 0 or _fold_ub_fits(x_2d.size(-1), elem_bytes))
    )


def _rms_norm_backward(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    grad_out_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not _needs_autograd(x_2d, weight, rstd, grad_out_2d) and _fused_backward_ready(
        x_2d, weight, rstd, grad_out_2d
    ):
        # One op: dx plus the device dgamma fold (bit-identical to
        # reduce_rows_fp32).
        dx, dw_fp32 = _C_npu.rmsnorm_ascend_backward_fused(
            x_2d.contiguous(),
            weight.contiguous(),
            rstd.contiguous().float(),
            grad_out_2d.contiguous(),
        )
        return dx, dw_fp32.to(weight.dtype)
    dx, rows = _rms_norm_backward_rows(x_2d, weight, rstd, grad_out_2d)
    return dx, _rows_to_weight(rows, weight)


def _fixed_rstd(x32: torch.Tensor, eps: float) -> torch.Tensor:
    """Shape-invariant per-row rstd.

    torch mean/sum select shape-dependent reduction kernels on NPU and flip
    single-ULP results between batch layouts (e.g. [1,7,H] vs [1,20,H]),
    which breaks the chunked-vs-full model invariance. The shared reference
    splits the row sum into fixed 32-wide chunks, so the intermediate shapes
    -- and hence the reduction kernels -- never depend on the batch layout.

    Zero-row inputs and zero-width hidden sizes are handled here (Ascend
    local) without changing the shared reference semantics: M=0 yields an
    empty rstd, while H=0 is rejected explicitly.
    """
    from rl_engine.reference.norm.rms_norm import shape_invariant_rstd

    if x32.dim() > 0 and x32.size(-1) == 0:
        raise ValueError("RMSNorm requires a non-empty last dimension")
    if x32.numel() == 0:
        return torch.empty(x32.shape[:-1], device=x32.device, dtype=x32.dtype)
    return shape_invariant_rstd(x32, float(eps)).contiguous()


_FUSED_CHUNK_LIMIT = 64


def _npu_fused_available() -> bool:
    """Whether the in-kernel-rstd forward is compiled in."""
    ext = _npu_ext()
    return ext is not None and hasattr(ext, "rmsnorm_ascend_forward_fused")


def _fused_rstd_supported(hidden: int) -> bool:
    """H splits into 32-wide chunks whose count is a power of two <= limit."""
    if not _npu_fused_available():
        return False
    chunks = hidden // 32
    return hidden % 32 == 0 and 0 < chunks <= _FUSED_CHUNK_LIMIT and (chunks & (chunks - 1)) == 0


class _RMSNormAscendFunction(torch.autograd.Function):
    # Autograd wrapper: fused forward (in-kernel rstd) and the reference
    # backward VJP reusing the saved rstd.

    @staticmethod
    def forward(ctx, x, weight, eps):
        lead_shape = x.shape[:-1]
        hidden = x.size(-1)
        if hidden == 0:
            raise ValueError("RMSNorm requires a non-empty last dimension")

        x_2d = x.reshape(-1, hidden).contiguous()

        if _fused_rstd_supported(hidden):
            # rstd is computed in-kernel with the reference arithmetic.
            y, rstd = _C_npu.rmsnorm_ascend_forward_fused(x_2d, weight, float(eps))
        else:
            # Fallback: host rstd with the reference torch ops.
            x_f = x_2d.float()
            rstd = _fixed_rstd(x_f, float(eps))
            y = _C_npu.rmsnorm_ascend(x_2d, weight, rstd)

        ctx.save_for_backward(x, weight, rstd)
        ctx.eps = eps
        ctx.lead_shape = lead_shape
        return y.reshape(lead_shape + (hidden,))

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, rstd = ctx.saved_tensors
        hidden = x.size(-1)
        needs_x, needs_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1]

        if not needs_x and not needs_weight:
            return None, None, None

        x_2d = x.reshape(-1, hidden).contiguous()
        grad_out_2d = grad_output.reshape(-1, hidden).contiguous()
        if torch.is_grad_enabled():
            # Recompute rstd on saved x; extension kernels do not record a graph.
            rstd = _fixed_rstd(x_2d.float(), float(ctx.eps))
            dx, rows = _rms_norm_backward_rows_portable(x_2d, weight, rstd, grad_out_2d)
            dx = dx if needs_x else None
            dw = _rows_to_weight(rows, weight) if needs_weight else None
        elif needs_x and needs_weight:
            dx, dw = _rms_norm_backward(x_2d, weight, rstd, grad_out_2d)
        elif needs_x:
            # dx-only: the row-contribution extension still exports rows;
            # skipping that export would need a write_rows binding switch.
            dx, _ = _rms_norm_backward_rows(x_2d, weight, rstd, grad_out_2d)
            dw = None
        else:
            # dgamma only: use the fused fold, discard dx (still cheaper
            # than the Python fold).
            if _fused_backward_ready(x_2d, weight, rstd, grad_out_2d):
                _, dw_fp32 = _C_npu.rmsnorm_ascend_backward_fused(
                    x_2d.contiguous(),
                    weight.contiguous(),
                    rstd.contiguous().float(),
                    grad_out_2d.contiguous(),
                )
                dx, dw = None, dw_fp32.to(weight.dtype)
            else:
                _, rows = _rms_norm_backward_rows(x_2d, weight, rstd, grad_out_2d)
                dx, dw = None, _rows_to_weight(rows, weight)

        if dx is not None:
            dx = dx.reshape(ctx.lead_shape + (hidden,))
        return dx, dw, None


class RMSNormAscendOp:
    # Ascend C batch-invariant RMSNorm (forward kernel).

    def __init__(self) -> None:
        ext = _npu_ext()
        if ext is None or not hasattr(ext, "rmsnorm_ascend"):
            raise RuntimeError(
                "rmsnorm_ascend is not compiled into the extension. Rebuild with "
                "KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host: 'pip install -e .'"
            )
        self._run_lock = Lock()
        self._last_run: dict[str, Any] = {}
        logger.info("Successfully linked to precompiled _C_npu.rmsnorm_ascend kernel.")

    def _ensure_run_state(self) -> Lock:
        lock = getattr(self, "_run_lock", None)
        if lock is None:
            lock = Lock()
            self._run_lock = lock
            self._last_run = {}
        return lock

    @property
    def last_run(self) -> dict[str, Any]:
        with self._ensure_run_state():
            return dict(self._last_run)

    def _record_run(self, *, kernel: str, fallback: bool) -> None:
        with self._ensure_run_state():
            self._last_run = {"forward_kernel": kernel, "fallback": fallback}

    def _reset_last_run(self) -> None:
        with self._ensure_run_state():
            self._last_run = {}

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        return self.forward(x, weight, eps=eps)

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        if weight.dim() != 1 or weight.shape[0] != x.shape[-1]:
            raise ValueError(
                f"weight must be 1-D of size x.shape[-1]={x.shape[-1]}, "
                f"got tuple(weight.shape)={tuple(weight.shape)}"
            )

        if not _ascend_supported(x) or weight.dtype != x.dtype:
            self._record_run(kernel="native_fallback", fallback=True)
            return _fallback_op()(x, weight, eps=eps)

        self._record_run(kernel="rmsnorm_ascend", fallback=False)
        return _RMSNormAscendFunction.apply(x, weight, eps)

    def parameter_vjp_contributions_fp32(
        self, *, x: torch.Tensor, weight: torch.Tensor, grad_output: torch.Tensor, eps: float = 1e-6
    ) -> dict[str, torch.Tensor]:
        """Canonical row-fold parameter contribution (the CUDA twin).

        dweight = sum_rows grad * x * rstd: each row's FP32 contribution is
        returned separately, and the C4 harness accumulates the per-row
        contributions in FP32 across call spans, so chunked / padded /
        permuted / singleton-aggregated layouts sum the same row
        contributions in the same order and produce a bitwise-identical
        weight gradient.
        """
        del weight
        x32 = x.float()
        rstd = _fixed_rstd(x32, float(eps))
        rows = grad_output.float() * x32 * rstd.unsqueeze(-1)
        return {"weight": rows}


def rmsnorm_ascend(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    return RMSNormAscendOp()(x, weight, eps=eps)
