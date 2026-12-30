# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Wan 2.1/2.2 token linear with FP32 bias addition (RFC #1352 row 07).

Contract ``wan-token-linear-v1``:
- BF16 operands accumulate in FP32, add optional BF16 or FP32 bias in FP32, and
  round once to the output dtype (BF16 default, or FP32).
- On SM90 (NVIDIA H20 verified in this PR) and SM100 (B200 verified in review)
  with ``quack-kernels`` importable, TMA-aligned operands run
  ``quack.gemm_interface.gemm(..., tuned=False, split_k=1)``, which is verified
  bitwise-identical to the fixed-order Triton launch (``wan-token-linear-triton-v1``)
  across Wan 1.3B/5B shapes, including fused QKV vs three separate projections and
  weight gradients. Unaligned layouts or other architectures use the Triton launch.
- Bias gradients always use the shared deterministic 2-stage FP32 Triton reduction.
- Known limit: weight and bias gradients depend on how a batch is split into
  micro-batches.

Porting credit: the ``_resolve`` / ``_tma_layout`` / ``_quack_applies`` /
``readback`` launcher structure and environment switch follow
``rl_engine/backends/cuda/model_specific/minimax_h3/base_gemm.py`` on ``test-h3``
(RL-Kernel Contributors).

Environment variable ``RL_KERNEL_WAN_TOKEN_LINEAR_BACKEND``:
- ``auto`` (default): ``quack`` on SM90/SM100 when importable, else ``triton``.
- ``quack``: force ``quack`` (raise if not importable).
- ``triton``: always run the fixed-order Triton launch.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch

from rl_engine.backends.cuda.logprob._deterministic_autograd import needs_ad
from rl_engine.backends.shared.triton.gemm import wan_token_linear as wtl_triton
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.gemm.wan_token_linear import validate_wan_token_linear

CONTRACT = "wan-token-linear-v1"
ENV = "RL_KERNEL_WAN_TOKEN_LINEAR_BACKEND"
CHOICES = ("auto", "quack", "triton")
AUTO_CAPABILITIES = ((9, 0), (10, 0))
QUACK_KERNEL_ID = "quack.gemm_interface.gemm"
BACKWARD_IMPL = "exact_wan_token_linear_fp32_bias_bwd"


def _quack_gemm():
    from quack.gemm_interface import gemm as quack_gemm

    return quack_gemm


@functools.lru_cache(maxsize=None)
def _resolve(choice: str, capability: tuple[int, int]) -> str:
    if choice not in CHOICES:
        raise ValueError(f"{ENV}={choice!r}; expected one of {CHOICES}")
    if choice == "triton":
        return "triton"
    try:
        _quack_gemm()
    except ImportError as exc:
        if choice == "quack":
            raise RuntimeError(f"{ENV}=quack but quack is not importable: {exc}") from exc
        return "triton"
    if choice == "auto" and capability not in AUTO_CAPABILITIES:
        return "triton"
    return "quack"


def backend(device: torch.device | None = None) -> str:
    """Return ``quack`` or ``triton`` for ``device``."""
    capability = torch.cuda.get_device_capability(device)
    return _resolve(os.environ.get(ENV, "auto"), tuple(capability))


def _tma_layout(t: torch.Tensor) -> bool:
    if t.dim() != 2 or t.data_ptr() % 16 != 0:
        return False
    (rows, cols), (s0, s1) = t.shape, t.stride()
    # A shorter outer stride, such as the 0 of ``expand``, makes the rows share memory.
    return (s1 == 1 and s0 % 8 == 0 and s0 >= cols) or (s0 == 1 and s1 % 8 == 0 and s1 >= rows)


def _quack_bias_ok(bias: torch.Tensor | None, n: int) -> bool:
    if bias is None:
        return True
    return (
        bias.ndim == 1
        and bias.shape[0] == n
        and bias.dtype in (torch.bfloat16, torch.float32)
        and bias.is_cuda
        and bias.is_contiguous()
        and bias.data_ptr() % 16 == 0
    )


def _quack_applies(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> bool:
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
        and _quack_bias_ok(bias, b.shape[1])
        and (bias is None or bias.device == a.device)
        and backend(a.device) == "quack"
    )


def gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    a_t: bool = False,
    b_t: bool = False,
) -> torch.Tensor:
    """Compute ``A @ B (+ bias)`` in FP32 accumulation with one output cast."""
    if not a.is_cuda or a.device != b.device:
        raise ValueError("wan_token_linear gemm requires both operands on one CUDA device")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError(
            f"wan_token_linear gemm requires bfloat16 operands, got {a.dtype} and {b.dtype}"
        )
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    if resolved_out not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    a2 = a.t() if a_t else a
    b2 = b.t() if b_t else b
    if a2.shape[1] != b2.shape[0]:
        raise ValueError(f"reduction axes differ: {a2.shape[1]} vs {b2.shape[0]}")
    validate_wan_token_linear(a2, b2.t(), bias, out_dtype=resolved_out)
    return _run(a2, b2, bias, resolved_out)[0]


def _run(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, str]:
    """Run checked operands; return the product and the backend that computed it."""
    if _quack_applies(a, b, bias, out_dtype):
        with torch.cuda.device(a.device):
            out = _quack_gemm()(a, b, bias=bias, out_dtype=out_dtype, tuned=False, split_k=1)
        return out, "quack"
    return wtl_triton.triton_gemm(a, b, bias=bias, out_dtype=out_dtype), "triton"


def _as_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 2:
        return tensor
    last = tensor.shape[-1]
    try:
        return tensor.view(-1, last)
    except RuntimeError:
        return tensor.contiguous().view(-1, last)


class _WanTokenLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, out_dtype):
        x2d = _as_2d(x)
        has_bias = bias is not None
        out2d, _ = _run(x2d, weight.t(), bias, out_dtype)
        ctx.save_for_backward(x2d, weight)
        ctx.x_shape = x.shape
        ctx.has_bias = has_bias
        ctx.bias_dtype = bias.dtype if has_bias else None
        ctx.out_dtype = out_dtype
        return out2d.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        x2d, weight = ctx.saved_tensors
        grad2d = _as_2d(grad_out)
        dx = dw = db = None
        use_ieee = grad2d.dtype == torch.float32
        bwd_backends: list[str] = []
        if ctx.needs_input_grad[0]:
            if use_ieee:
                dx2d = wtl_triton.triton_ieee_gemm(grad2d, weight, out_dtype=x2d.dtype)
                bwd_backends.append("triton_ieee")
            else:
                dx2d, name = _run(grad2d, weight, None, x2d.dtype)
                bwd_backends.append(name)
            dx = dx2d.view(ctx.x_shape)
        if ctx.needs_input_grad[1]:
            if use_ieee:
                dw = wtl_triton.triton_ieee_gemm(grad2d, x2d, out_dtype=weight.dtype, a_t=True)
                bwd_backends.append("triton_ieee")
            else:
                dw, name = _run(grad2d.t(), x2d, None, weight.dtype)
                bwd_backends.append(name)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = wtl_triton.triton_dbias(grad2d, out_dtype=ctx.bias_dtype)

        kids: list[str] = []
        for bname in dict.fromkeys(bwd_backends):
            if bname == "triton_ieee":
                kids.append(wtl_triton.TRITON_IEEE_KERNEL_ID)
            elif bname == "quack":
                kids.append(QUACK_KERNEL_ID)
            else:
                kids.append(wtl_triton.TRITON_GEMM_KERNEL_ID)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            kids.append(wtl_triton.TRITON_DBIAS_KERNEL_ID)
        kid = "+".join(kids) if kids else QUACK_KERNEL_ID
        family = "cuda" if bwd_backends and all(b == "quack" for b in bwd_backends) else "triton"
        record_backward(
            "wan_token_linear",
            kernel_id=kid,
            impl=BACKWARD_IMPL,
            family=family,
        )
        return dx, dw, db, None


def wan_token_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply strict Wan token linear ``x @ weight.T (+ bias)`` with full backward."""
    resolved_out = validate_wan_token_linear(x, weight, bias, out_dtype=out_dtype)
    if not x.is_cuda:
        raise ValueError("wan_token_linear requires CUDA tensors")
    if not any(needs_ad(t) for t in (weight, x, bias) if t is not None):
        # The same product without the cost of an autograd Function. Forward-mode
        # derivatives and functorch transforms still go through it, as before.
        out2d, _ = _run(_as_2d(x), weight.t(), bias, resolved_out)
        return out2d.view(*x.shape[:-1], weight.shape[0])
    return _WanTokenLinearFn.apply(x, weight, bias, resolved_out)


def readback(device: torch.device | None = None) -> dict[str, Any]:
    """Return runtime backend provenance for strict readback."""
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
        "triton_contract": wtl_triton.TRITON_CONTRACT,
        "backend": name,
        "setting": os.environ.get(ENV, "auto"),
        "quack_version": version,
    }


class WanTokenLinearOp:
    """Operator wrapper for strict Wan 2.1/2.2 token linear projections."""

    op_class = "reduction"
    backward_impl = BACKWARD_IMPL

    @property
    def kernel_id(self) -> str:
        return QUACK_KERNEL_ID if backend() == "quack" else wtl_triton.TRITON_GEMM_KERNEL_ID

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return wan_token_linear(x, weight, bias, out_dtype=out_dtype)

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return wan_token_linear(x, weight, bias, out_dtype=out_dtype)

    def forward_fp32(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return wan_token_linear(x, weight, bias, out_dtype=torch.float32)

    @staticmethod
    def readback(device: torch.device | None = None) -> dict[str, Any]:
        return readback(device)


__all__ = [
    "AUTO_CAPABILITIES",
    "BACKWARD_IMPL",
    "CHOICES",
    "CONTRACT",
    "ENV",
    "QUACK_KERNEL_ID",
    "WanTokenLinearOp",
    "backend",
    "gemm",
    "readback",
    "wan_token_linear",
]
