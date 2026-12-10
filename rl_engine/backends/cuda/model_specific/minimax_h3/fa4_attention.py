# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""H3 full attention on FlashAttention 4 with its deterministic backward (grid ``attention="fa4"``).

The H3 grid's attention by default is #553 (``h3_full``: query-chunk recompute, a row-serial FP32
dK/dV chain the ring continues across CP ranks). At the G6 shape that is 47-73 % of the grid's GPU
time. This module runs the same non-causal MHA on FlashAttention 4's CuTe kernels through the
repo's strict FA4 core (``StrictFlashAttention4Core``: no split-KV, ``deterministic=True``,
FP32 accumulation, one downcast), so the arithmetic is FA4's, fixed:

* a row's output and ``dQ`` depend only on that row and all keys in a fixed tile order, ``dK`` /
  ``dV`` on all query rows in a fixed order: the bytes repeat, and do not depend on the other
  samples of the batch or on how many heads share the launch (each head is its own program);
  so TP (``56 / tp`` heads), Ulysses CP (``56 / (tp * cp)`` heads, whole sequence) and the
  single-GPU run give the same bytes, as the grid's bitwise gates require;
* softmax probabilities are rounded to BF16 before ``P @ V`` (the SDPA / provider level of
  accuracy), unlike #553, which keeps them in FP32. The two attentions are each deterministic, not
  bitwise equal to each other: a grid and its canonical run must use the same one.

There is no ring variant: FA4 has no entry that continues another rank's FP32 dK/dV accumulators,
so ``attention="fa4"`` runs with ``cp_mode="ulysses"`` only (``h3_tp.make_grid`` refuses the ring).
Missing FA4 raises (``StrictFlashAttentionUnavailable``); there is no fallback.
"""

from __future__ import annotations

import math
from typing import Any

import torch

CONTRACT = "h3-fa4-deterministic-v1"
NAME = "fa4"
LEGAL_HEADS = (56, 28, 14, 7)  # 56 / tp / cp for the grids the H3 tools run
HEAD_DIM = 128
SCALE = 1.0 / math.sqrt(HEAD_DIM)

_CORE: Any = None


def sdpa_backends() -> dict[str, bool]:
    """Which ``scaled_dot_product_attention`` backends PyTorch has enabled in this process."""

    cuda = torch.backends.cuda
    return {
        "cudnn": bool(cuda.cudnn_sdp_enabled()),
        "flash": bool(cuda.flash_sdp_enabled()),
        "efficient": bool(cuda.mem_efficient_sdp_enabled()),
        "math": bool(cuda.math_sdp_enabled()),
    }


def _set_sdpa_backends(enabled: dict[str, bool]) -> None:
    cuda = torch.backends.cuda
    cuda.enable_cudnn_sdp(enabled["cudnn"])
    cuda.enable_flash_sdp(enabled["flash"])
    cuda.enable_mem_efficient_sdp(enabled["efficient"])
    cuda.enable_math_sdp(enabled["math"])


def core():
    """The process's strict FA4 core (resolved once; raises when FA4 is unavailable).

    Resolving it leaves the process's SDPA backends as they were. Where FA4 comes from vLLM's
    bundled CuTe build, the first import of ``vllm`` turns cuDNN SDPA off for the whole process;
    a provider transformer in the same process (the P arms of a Diffusers run) would then run
    another attention backend than it does without FA4, with other bytes.
    """

    global _CORE
    if _CORE is None:
        from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core

        enabled = sdpa_backends()
        try:
            _CORE = StrictFlashAttention4Core()
        finally:
            _set_sdpa_backends(enabled)
    return _CORE


def readback() -> dict[str, Any]:
    """What ``attention`` runs, for the grid report."""

    c = core()
    return {
        "contract": CONTRACT,
        "backend": c.backend_id,
        "api_source": c.api_source,
        "package_version": c.package_version,
        "num_splits": c.num_splits,
        "deterministic_backward": c.deterministic_backward,
    }


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Non-causal H3 attention of BF16 ``(B, S, H, 128)`` Q / K / V (Q, K normalised and rotated),
    ``H`` in ``LEGAL_HEADS``; returns ``(B, S, H, 128)`` BF16 with autograd to Q, K, V."""

    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.dim() != 4 or t.shape != q.shape:
            raise ValueError(
                f"H3 FA4 attention takes equal (B, S, H, 128) tensors, {name} is {tuple(t.shape)}"
            )
    if any(t.dtype != torch.bfloat16 or not t.is_cuda for t in (q, k, v)):
        raise ValueError("H3 FA4 attention takes BF16 CUDA tensors")
    if q.shape[2] not in LEGAL_HEADS or q.shape[3] != HEAD_DIM:
        raise ValueError(f"H3 FA4 attention takes (B, S, H, {HEAD_DIM}) with H in {LEGAL_HEADS}")
    q, k, v = (t.contiguous() for t in (q, k, v))
    return core().forward_bshd_with_lse(q, k, v, causal=False, scale=SCALE).out
