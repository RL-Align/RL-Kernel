# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict forward-only unmasked self-attention on CUDA (RFC #1538 row 09).

The operator takes projected BF16/FP16 Q, K and V in PyTorch SDPA's
``[B, H, S, D]`` layout and calls the shared FlashAttention-4 CuTe core with
``causal=False``, no masks and Split-KV disabled. It is forward only: inputs
that require gradients are rejected instead of taking a second autograd path.
The same callable and provenance serve eval/no-grad and grad-enabled calls.
"""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core
from rl_engine.contracts.operators.attention import STRICT_ATTENTION_PRODUCTION_CORE_ID


@dataclass(frozen=True)
class UnmaskedSelfAttentionResult:
    """Output and auditable identity of one unmasked self-attention call."""

    out: Tensor
    provenance: dict[str, Any]


def _resolve_package_version(core: StrictFlashAttention4Core) -> str:
    version = getattr(core, "package_version", "unknown")
    if version not in (None, "", "unknown"):
        return str(version)
    api_source = getattr(core, "api_source", "")
    packages = (
        ("flash-attn-4", "flash-attn") if api_source == "flash_attn.cute.interface" else ("vllm",)
    )
    for package in packages:
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "unknown"


class UnmaskedSelfAttentionOp:
    """Forward-only unmasked self-attention over ``[B, H, S, D]`` inputs."""

    backend_id = "rlkernel.cuda.attention.unmasked_self_attention.fa4.v1"
    core_id = STRICT_ATTENTION_PRODUCTION_CORE_ID
    op_class = "attention"
    forward_only = True

    def __init__(self, *, core: StrictFlashAttention4Core | None = None) -> None:
        self._core = StrictFlashAttention4Core() if core is None else core
        if getattr(self._core, "core_id", None) != self.core_id:
            raise RuntimeError("unmasked_self_attention requires the strict FlashAttention-4 core")
        op = getattr(self._core, "_op", None)
        if callable(op):
            self.kernel_function = f"{op.__module__}.{op.__qualname__}"
        else:
            self.kernel_function = f"{getattr(self._core, 'api_source', 'unknown')}.flash_attn_func"
        self.package_version = _resolve_package_version(self._core)

    def __call__(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return self.forward(q, k, v)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return self.forward_with_provenance(q, k, v).out

    def forward_with_provenance(
        self, q: Tensor, k: Tensor, v: Tensor
    ) -> UnmaskedSelfAttentionResult:
        self._validate_inputs(q, k, v)
        # FA4's strict core consumes [B, S, H, D]; SDPA's public layout is BHSD.
        result = self._core.forward_bshd_with_lse(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            causal=False,
            scale=None,
            output_dtype=q.dtype,
        )
        out = result.out.transpose(1, 2).contiguous()
        provenance = dict(result.provenance)
        provenance.update(
            {
                "attention_backend": self.backend_id,
                "kernel_function": self.kernel_function,
                "fa_package_version": self.package_version,
                "input_layout": "BHSD",
                "causal": False,
                "mask": None,
                "dropout_p": 0.0,
                "forward_only": True,
                "head_dim": int(q.shape[-1]),
                "seq_len": int(q.shape[-2]),
                "num_heads": int(q.shape[-3]),
            }
        )
        return UnmaskedSelfAttentionResult(out=out, provenance=provenance)

    @staticmethod
    def _validate_inputs(q: Tensor, k: Tensor, v: Tensor) -> None:
        if not all(isinstance(t, Tensor) for t in (q, k, v)):
            raise TypeError("unmasked_self_attention requires tensor q, k and v")
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError(
                "unmasked_self_attention requires q/k/v as 4-D [B, H, S, D], "
                f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        if q.shape != k.shape or q.shape != v.shape:
            raise ValueError(
                "unmasked_self_attention requires equal q/k/v shapes for self-attention, "
                f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        batch, heads, seq_len, head_dim = q.shape
        if batch < 1 or heads < 1 or seq_len < 1 or head_dim < 1:
            raise ValueError("unmasked_self_attention requires positive [B, H, S, D] dimensions")
        if not (q.is_cuda and k.is_cuda and v.is_cuda):
            raise ValueError("unmasked_self_attention requires CUDA q/k/v tensors")
        if not (q.device == k.device == v.device):
            raise ValueError("unmasked_self_attention requires q/k/v on one CUDA device")
        if q.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("unmasked_self_attention supports BF16/FP16 only, got " f"{q.dtype}")
        if k.dtype != q.dtype or v.dtype != q.dtype:
            raise ValueError("unmasked_self_attention requires q/k/v to share one dtype")
        if q.requires_grad or k.requires_grad or v.requires_grad:
            raise RuntimeError(
                "unmasked_self_attention is forward-only; q/k/v must not require gradients"
            )


__all__ = ["UnmaskedSelfAttentionOp", "UnmaskedSelfAttentionResult"]
