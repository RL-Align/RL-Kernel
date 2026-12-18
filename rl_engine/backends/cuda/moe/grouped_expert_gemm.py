# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Grouped BF16 expert GEMM for the strict G7 path (#872 task 25, plan step P3b).

All experts' GEMMs run as one grouped launch instead of one ``det_gemm`` call per
expert. Rows are sorted by expert, so expert ``e`` owns rows ``offs[e-1]:offs[e]``
(``offs`` = cumulative row counts, int32, one entry per expert, empty experts allowed).

* forward     ``Y_e  = X_e  @ W_e.T``  (``[R, K] x [E, N, K] -> [R, N]``)
* input grad  ``dX_e = dY_e @ W_e``    (``[R, N] x [E, N, K] -> [R, K]``)
* weight grad ``dW_e = dY_e.T @ X_e``  (``[R, N], [R, K] -> [E, N, K]``)

Implementation: ``torch._grouped_mm`` (CUTLASS grouped GEMM in PyTorch; reused under the
#420 reuse-if-batch-invariant rule). It accumulates each output tile over K in FP32 in a
fixed order, with no split-K, so a row's forward and input-gradient result does not depend
on how many rows its expert received, and an expert's weight gradient does not depend on
other experts' rows. The G7 probe (``scripts/check_moe_g7_probe.py --experts grouped``)
qualifies this per platform: run-to-run, row-invariance, and the split-K negative control.

Its bits are its own: they are not the per-expert ``det_gemm`` ``cublaslt_nosplitk`` bits
(decision D14), so both sides of a strict comparison must pin this backend (D12). There is
no silent fallback: unsupported devices, dtypes or layouts raise.
"""

from __future__ import annotations

import torch

GROUPED_GEMM_BACKEND_ID = "rlkernel.moe_grouped_gemm.torch_grouped_mm.v1"

# CUTLASS grouped GEMM in torch: SM90 (Hopper) and SM100 (Blackwell datacenter). Other
# architectures take torch's per-group fallback, whose bits differ.
_SUPPORTED_MAJOR = (9, 10)


def grouped_gemm_backend_id() -> str:
    return GROUPED_GEMM_BACKEND_ID


def grouped_gemm_unsupported_reason(device: torch.device | None = None) -> str | None:
    """Why the grouped backend cannot run on ``device``, or ``None`` when it can."""

    if not hasattr(torch, "_grouped_mm"):
        return f"torch {torch.__version__} has no _grouped_mm"
    if not torch.cuda.is_available():
        return "CUDA is not available"
    major, minor = torch.cuda.get_device_capability(device)
    if major not in _SUPPORTED_MAJOR:
        return f"compute capability {major}.{minor} is not SM90 or SM100"
    return None


def _require_supported(device: torch.device) -> None:
    if device.type != "cuda":
        raise RuntimeError(f"{GROUPED_GEMM_BACKEND_ID} needs a CUDA tensor, got {device}")
    reason = grouped_gemm_unsupported_reason(device)
    if reason is not None:
        raise RuntimeError(f"{GROUPED_GEMM_BACKEND_ID} unavailable: {reason}")


def expert_offsets(counts: torch.Tensor) -> torch.Tensor:
    """Cumulative row offsets (int32) from per-expert row counts."""

    if counts.dim() != 1:
        raise ValueError("counts must be 1-D")
    return torch.cumsum(counts, dim=0, dtype=torch.int32)


def _check_problem(
    tensors: tuple[torch.Tensor, ...], offs: torch.Tensor, rows: int, experts: int, n: int, k: int
) -> None:
    """Shared checks: BF16, one CUDA device, int32 offsets [E], 16-byte aligned N and K."""

    for t in tensors:
        if t.dtype != torch.bfloat16:
            raise TypeError(f"grouped expert GEMM is BF16 only, got {t.dtype}")
        if t.device != offs.device:
            raise ValueError("operands and offs must be on one device")
    if offs.dtype != torch.int32 or offs.dim() != 1 or offs.shape[0] != experts:
        raise ValueError(f"offs must be int32 [E={experts}], got {offs.dtype} {tuple(offs.shape)}")
    # CUTLASS needs 16-byte aligned row strides: N and K multiples of 8 BF16 elements.
    if n % 8 or k % 8:
        raise ValueError(f"N and K must be multiples of 8, got N={n}, K={k}")
    if rows < 0:
        raise ValueError("negative row count")
    _require_supported(offs.device)


def grouped_expert_forward(
    x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """``Y_e = X_e @ W_e.T`` for every expert, ``[R, N]``."""

    if x.dim() != 2 or weight.dim() != 3 or x.shape[1] != weight.shape[2]:
        raise ValueError(f"expected x [R, K], weight [E, N, K]; got {x.shape}, {weight.shape}")
    _check_problem((x, weight), offs, x.shape[0], *weight.shape)
    return torch._grouped_mm(x.contiguous(), weight.transpose(-2, -1), offs=offs)


def grouped_expert_input_grad(
    grad_out: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """``dX_e = dY_e @ W_e`` for every expert, ``[R, K]``."""

    if grad_out.dim() != 2 or weight.dim() != 3 or grad_out.shape[1] != weight.shape[1]:
        raise ValueError(
            f"expected dY [R, N], weight [E, N, K]; got {grad_out.shape}, {weight.shape}"
        )
    _check_problem((grad_out, weight), offs, grad_out.shape[0], *weight.shape)
    return torch._grouped_mm(grad_out.contiguous(), weight.contiguous(), offs=offs)


def grouped_expert_weight_grad(
    x: torch.Tensor, grad_out: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """``dW_e = dY_e.T @ X_e`` for every expert, ``[E, N, K]``; empty experts get zeros."""

    if x.dim() != 2 or grad_out.dim() != 2 or x.shape[0] != grad_out.shape[0]:
        raise ValueError(f"expected x [R, K], dY [R, N]; got {x.shape}, {grad_out.shape}")
    _check_problem((x, grad_out), offs, x.shape[0], offs.shape[0], grad_out.shape[1], x.shape[1])
    return torch._grouped_mm(grad_out.contiguous().t(), x.contiguous(), offs=offs)


class _GroupedExpertLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, offs):  # type: ignore[override]
        ctx.save_for_backward(x, weight, offs)
        return grouped_expert_forward(x, weight, offs)

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        x, weight, offs = ctx.saved_tensors
        grad_out = grad_out.to(torch.bfloat16).contiguous()
        dx = grouped_expert_input_grad(grad_out, weight, offs) if ctx.needs_input_grad[0] else None
        dw = grouped_expert_weight_grad(x, grad_out, offs) if ctx.needs_input_grad[1] else None
        return dx, dw, None


def grouped_expert_linear(
    x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """Differentiable ``Y_e = X_e @ W_e.T`` over expert-sorted rows (one grouped launch)."""

    return _GroupedExpertLinearFn.apply(x, weight, offs)
