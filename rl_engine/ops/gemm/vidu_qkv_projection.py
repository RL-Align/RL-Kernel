# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict multi-stream QKV / output projections for Vidu S3 attention (#1015 item 08).

Each attention stream (video ``x``, audio ``a``, caption ``c``; reference tokens
reuse the ``x`` weights) applies a bias-free ``Linear(hidden, 3 * heads * head_dim)``
whose output is *per-head interleaved*: ``unflatten(-1, (heads, 3, head_dim))`` and
then ``unbind(-2)`` gives ``q, k, v``. The output projection is a bias-free
``Linear(heads * head_dim, hidden)``.

Strict profile: forward and dX run on the pinned DeepGEMM BF16 GEMM
(``Bf16Linear``: ``bf16_gemm_nt`` / ``bf16_gemm_nn``, FP32 accumulation), whose batch
invariance at the Vidu shapes is recorded by ``scripts/probe_vidu_s3_deepgemm_bf16_bi.py``.
When DeepGEMM is unavailable the op falls back to the repo's deterministic ``det_gemm``
(fixed K tree, no split-K). The choice depends only on availability/configuration
(``RL_KERNEL_VIDU_QKV_BACKEND`` = ``auto`` | ``deepgemm`` | ``det_gemm``), never on M, and is
reported by :func:`vidu_qkv_backend_report`. dW reduces over tokens (only run-to-run determinism
applies): DeepGEMM ``bf16_gemm_tn`` on the DeepGEMM backend, the fixed-order ``det_gemm``
weight-gradient kernel on the fallback. The head split is a pure layout change.

Layout contract of the returned tensors: ``q``, ``k`` and ``v`` are each
``[tokens, heads, head_dim]`` BF16 and **contiguous** (they are three slices of one
``[3, tokens, heads, head_dim]`` buffer, so each slice is individually contiguous).

Semantics derived from the Vidu-S3 inference modules (engine/transformer/modules/
dense.py ``DenseAttention`` and moe.py ``MoEAttention``, upstream commit 8bbc0e7f).
This file is a clean-room implementation; no upstream code is reproduced.
"""

from __future__ import annotations

import os

import torch

from rl_engine.kernels.ops.cuda.matmul.bf16_linear import Bf16Linear
from rl_engine.kernels.ops.cuda.matmul.deepgemm import (
    DeepGemmUnavailable,
    require_deepgemm,
)
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.gemm.det_gemm import (
    DetGemmOp,
    det_gemm_backend_id,
    det_gemm_linear,
    det_gemm_linear_input_gradient,
    det_gemm_linear_weight_gradient,
)

__all__ = [
    "VIDU_STREAMS",
    "vidu_qkv_backend_report",
    "vidu_qkv_projection",
    "vidu_out_projection",
    "vidu_multistream_qkv",
    "vidu_qkv_projection_reference",
    "vidu_out_projection_reference",
]

VIDU_STREAMS = ("x", "a", "c")
_BACKEND_ENV = "RL_KERNEL_VIDU_QKV_BACKEND"


def vidu_qkv_backend_report(device=None) -> dict:
    """Requested vs actual strict GEMM backend (provenance). Raises if the request cannot be met."""

    requested = os.getenv(_BACKEND_ENV, "auto").strip().lower()
    if requested not in {"auto", "deepgemm", "det_gemm"}:
        raise RuntimeError(f"{_BACKEND_ENV} must be auto, deepgemm or det_gemm, got {requested!r}")
    reason = None
    if requested != "det_gemm":
        try:
            _, cap = require_deepgemm(device)
            return {
                "requested": requested,
                "actual": "deepgemm_bf16",
                "fallback": False,
                "deep_gemm_version": cap.version,
                "dw": "deepgemm_bf16_gemm_tn",
            }
        except DeepGemmUnavailable as exc:
            if requested == "deepgemm":
                raise RuntimeError(f"DeepGEMM backend requested but unavailable: {exc}") from exc
            reason = str(exc)
    return {
        "requested": requested,
        "actual": "det_gemm",
        "fallback": requested == "auto",
        "reason": reason,
        "dw": "det_gemm_db",
    }


def _require_backend(device) -> None:
    """Fail closed: the chosen backend must be usable (the det_gemm path needs its extension)."""

    if not _use_deepgemm(device):
        DetGemmOp()


def _use_deepgemm(device) -> bool:
    return vidu_qkv_backend_report(device)["actual"] == "deepgemm_bf16"


def _linear_fwd(x, weight):
    if _use_deepgemm(x.device):
        return Bf16Linear(weight)(x)
    return det_gemm_linear(x, weight)


def _linear_dx(dy, weight):
    if _use_deepgemm(dy.device):
        return Bf16Linear(weight).backward_dx(dy)
    return det_gemm_linear_input_gradient(dy, weight)


def _linear_dw(x, dy):
    if _use_deepgemm(dy.device):
        # dW = dY.T @ X reduces over tokens, so only run-to-run determinism applies (probed for the
        # Vidu shapes); DeepGEMM reduces K = M in a fixed order, no split-K or atomics.
        dw = torch.empty(dy.shape[1], x.shape[1], dtype=torch.bfloat16, device=dy.device)
        if x.shape[0]:
            require_deepgemm(dy.device)[0].bf16_gemm_tn(dy, x, dw)
        else:
            dw.zero_()
        return dw
    return det_gemm_linear_weight_gradient(x, dy)


def _check_inputs(x: torch.Tensor, weight: torch.Tensor, out_features: int | None) -> None:
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("strict Vidu projection requires BF16 activations and weights")
    if not (x.is_cuda and weight.is_cuda):
        raise RuntimeError("strict Vidu projection requires CUDA tensors")
    if x.dim() != 2 or weight.dim() != 2:
        raise ValueError(
            f"expected x [tokens, in] and weight [out, in], got {tuple(x.shape)} / "
            f"{tuple(weight.shape)}"
        )
    if x.shape[1] != weight.shape[1]:
        raise ValueError(f"in_features mismatch: x {x.shape[1]} vs weight {weight.shape[1]}")
    if out_features is not None and weight.shape[0] != out_features:
        raise ValueError(f"weight has {weight.shape[0]} output rows, expected {out_features}")


def _split_heads(y: torch.Tensor, heads: int, head_dim: int):
    """[T, heads*3*head_dim] interleaved -> three contiguous [T, heads, head_dim]."""
    tokens = y.shape[0]
    packed = torch.empty((3, tokens, heads, head_dim), dtype=y.dtype, device=y.device)
    packed.copy_(y.view(tokens, heads, 3, head_dim).permute(2, 0, 1, 3))
    return packed[0], packed[1], packed[2]


def _merge_heads(dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`_split_heads` for gradients: -> [T, heads*3*head_dim]."""
    tokens, heads, head_dim = dq.shape
    dy = torch.empty((tokens, heads, 3, head_dim), dtype=torch.bfloat16, device=dq.device)
    dy[:, :, 0, :] = dq
    dy[:, :, 1, :] = dk
    dy[:, :, 2, :] = dv
    return dy.view(tokens, heads * 3 * head_dim)


class _VQKVFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, heads, head_dim):
        ctx.save_for_backward(x, weight)
        ctx.heads, ctx.head_dim = heads, head_dim
        y = _linear_fwd(x, weight)
        return _split_heads(y, heads, head_dim)

    @staticmethod
    def backward(ctx, dq, dk, dv):
        x, weight = ctx.saved_tensors
        heads, head_dim = ctx.heads, ctx.head_dim
        tokens = x.shape[0]
        zeros = None

        def _g(g):
            nonlocal zeros
            if g is None:
                if zeros is None:
                    zeros = torch.zeros(
                        (tokens, heads, head_dim), dtype=torch.bfloat16, device=x.device
                    )
                return zeros
            return g.to(torch.bfloat16)

        dy = _merge_heads(_g(dq), _g(dk), _g(dv))
        dx = _linear_dx(dy, weight) if ctx.needs_input_grad[0] else None
        dw = _linear_dw(x, dy) if ctx.needs_input_grad[1] else None
        record_backward(
            "vidu_qkv_projection",
            kernel_id="deepgemm.bf16_gemm_nn+bf16_gemm_tn"
            if _use_deepgemm(dy.device)
            else det_gemm_backend_id(),
            impl="strict_bf16_gemm",
            family="cuda",
        )
        return dx, dw, None, None


class _VOutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight):
        ctx.save_for_backward(h, weight)
        return _linear_fwd(h, weight)

    @staticmethod
    def backward(ctx, dy):
        h, weight = ctx.saved_tensors
        dy = dy.contiguous().to(torch.bfloat16)
        dh = _linear_dx(dy, weight) if ctx.needs_input_grad[0] else None
        dw = _linear_dw(h, dy) if ctx.needs_input_grad[1] else None
        record_backward(
            "vidu_out_projection",
            kernel_id="deepgemm.bf16_gemm_nn+bf16_gemm_tn"
            if _use_deepgemm(dy.device)
            else det_gemm_backend_id(),
            impl="strict_bf16_gemm",
            family="cuda",
        )
        return dh, dw


def vidu_qkv_projection(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    heads: int = 32,
    head_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict QKV projection with per-head ``(q, k, v)`` interleaved output.

    Args:
        x: ``[tokens, hidden]`` BF16.
        weight: ``[3 * heads * head_dim, hidden]`` BF16 (native ``nn.Linear`` layout).
            For a TP shard pass the rank's ``[3 * (heads // tp) * head_dim, hidden]``
            slice and the local ``heads``.
    Returns:
        ``q, k, v``, each ``[tokens, heads, head_dim]`` BF16 contiguous.
    """

    _check_inputs(x, weight, 3 * heads * head_dim)
    _require_backend(x.device)
    return _VQKVFn.apply(x.contiguous(), weight.contiguous(), heads, head_dim)


def vidu_out_projection(h: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Strict bias-free output projection. ``h``: ``[tokens, heads*head_dim]`` (flattened
    attention output), ``weight``: ``[hidden, heads*head_dim]``."""

    _check_inputs(h, weight, None)
    _require_backend(h.device)
    return _VOutFn.apply(h.contiguous(), weight.contiguous())


def vidu_multistream_qkv(
    hidden: dict[str, torch.Tensor],
    weights: dict[str, torch.Tensor],
    *,
    heads: int = 32,
    head_dim: int = 128,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run the x/a/c QKV projections. Streams are independent GEMMs with their own
    weights; each stream's rows are computed exactly as if it were alone, so the
    result does not depend on which other streams are present or their token counts.
    Reference tokens are projected with the ``x`` weights by passing them under key
    ``"x"`` in a separate call."""

    unknown = set(hidden) - set(VIDU_STREAMS)
    if unknown:
        raise KeyError(f"unknown Vidu streams {sorted(unknown)}; expected subset of {VIDU_STREAMS}")
    missing = set(hidden) - set(weights)
    if missing:
        raise KeyError(f"missing QKV weights for streams {sorted(missing)}")
    return {
        s: vidu_qkv_projection(h, weights[s], heads=heads, head_dim=head_dim)
        for s, h in hidden.items()
    }


# --------------------------------------------------------------------------- #
# Pure-torch references (FP32 ground truth per the WS1 precision standard).
# --------------------------------------------------------------------------- #
def vidu_qkv_projection_reference(
    x: torch.Tensor, weight: torch.Tensor, *, heads: int = 32, head_dim: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 reference: BF16 values upcast, FP32 GEMM (TF32 off), FP32 outputs."""

    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        y = x.float() @ weight.float().t()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    q, k, v = y.unflatten(-1, (heads, 3, head_dim)).unbind(-2)
    return q.contiguous(), k.contiguous(), v.contiguous()


def vidu_out_projection_reference(h: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return h.float() @ weight.float().t()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
