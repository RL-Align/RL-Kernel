# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gated DeltaNet FP32 gates and Q/K L2 norm, CUDA (RFC #954 row 19).

Arithmetic (the executable specification this row pins; see the header of
``csrc/cuda/linear_attn/gdn_gates_l2norm.cu``):

* L2 norm of a length-K row: lane ``j`` of 32 left-folds ``x[j]^2, x[j+32]^2, ...``, the 32
  partial sums are combined by the xor butterfly 16, 8, 4, 2, 1, then
  ``y = x / sqrt(sum + 1e-6)``. ``q`` is then multiplied by ``scale``. FP32 out, no cast back.
* ``softplus20(x) = x if x > 20 else log1p(exp(x))``; ``g = -exp(A_log) * softplus20(a + dt_bias)``;
  ``beta = 1 / (1 + exp(-b))``. ``A_log`` / ``dt_bias`` may be BF16 or FP16 and are widened exactly.

Every operation is an explicit IEEE round-to-nearest intrinsic and one warp owns one row, so
the result of a row does not depend on the number of rows, the packing or the call entry.
"""

from __future__ import annotations

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE

GATES_L2NORM_BACKEND_ID = "rlkernel.gdn_gates_l2norm.cuda.v1"


def validate_gates_l2norm_arguments(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    head_dim: int,
) -> None:
    if mixed_qkv.ndim != 2 or a.ndim != 2 or a.shape != b.shape or a.shape[0] != mixed_qkv.shape[0]:
        raise ValueError("expected mixed_qkv [T, W] and a / b [T, HV]")
    hv = a.shape[1]
    if num_k_heads <= 0 or hv <= 0 or head_dim <= 0:
        raise ValueError("num_k_heads, HV and head_dim must be positive")
    if hv % num_k_heads or head_dim % 32:
        raise ValueError("HV must be a multiple of the q/k heads and head_dim a multiple of 32")
    if mixed_qkv.shape[1] != 2 * num_k_heads * head_dim + hv * head_dim:
        raise ValueError("mixed_qkv width must be 2*H*K + HV*V with V == K")
    if mixed_qkv.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("mixed_qkv must be FP32, BF16 or FP16")
    if a.dtype != mixed_qkv.dtype or b.dtype != mixed_qkv.dtype:
        raise ValueError("a and b must have the dtype of mixed_qkv")
    for name, tensor in (("A_log", A_log), ("dt_bias", dt_bias)):
        if tensor.shape != (hv,) or tensor.dtype not in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
        ):
            raise ValueError(f"{name} must be [HV] FP32, BF16 or FP16")
    if A_log.dtype != dt_bias.dtype:
        raise ValueError("A_log and dt_bias must have one dtype")
    if dt_bias.device != A_log.device:
        raise ValueError("dt_bias must be on the device of A_log")
    for name, tensor in (("mixed_qkv", mixed_qkv), ("a", a), ("b", b)):
        if tensor.device != A_log.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on the device of A_log")


def gdn_gates_l2norm_cuda(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    num_k_heads: int,
    head_dim: int,
    scale: float,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return FP32 ``(q [T, H, K], k [T, H, K], g [T, HV], beta [T, HV])``."""
    if not (_EXT_AVAILABLE and hasattr(_C, "gdn_gates_l2norm")):
        raise RuntimeError("gdn_gates_l2norm CUDA extension is unavailable; rebuild rl_engine._C")
    if not mixed_qkv.is_cuda:
        raise ValueError("mixed_qkv must be a CUDA tensor")
    validate_gates_l2norm_arguments(mixed_qkv, a, b, A_log, dt_bias, num_k_heads, head_dim)
    q, k, g, beta = _C.gdn_gates_l2norm(
        mixed_qkv,
        a,
        b,
        A_log.contiguous(),
        dt_bias.contiguous(),
        num_k_heads,
        head_dim,
        float(scale),
        bool(use_qk_l2norm),
    )
    return q, k, g, beta
