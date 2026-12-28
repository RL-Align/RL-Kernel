# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ascend NPU deterministic standard-softmax attention (issue #147).

Forward: QK -> masked softmax+LSE -> PV (all FP32 intermediate) on an
Ascend C kernel (`_C_npu.deterministic_attention_ascend`). Every
(b, q_head, row) is reduced end-to-end by one AI-core block with a fixed
64-key tile order and no split-K merge, so per-row numerics are
batch-invariant (the same algorithm as the Triton reference and the CUDA
deterministic op).

Backward (BF16 and FP16): the Ascend C VJP recomputes P/dS and evaluates
dQ/dK/dV in fixed logical reduction orders with FP32 accumulation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import groupby
from operator import index
from typing import Any, Optional

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from rl_engine.utils.logger import logger

_C_npu: Any = None
try:
    from rl_engine import _C_npu

    _NPU_EXT_AVAILABLE = True
except ImportError:  # pragma: no cover - Ascend extension not built
    _NPU_EXT_AVAILABLE = False

_HEAD_DIMS = (128, 256)


class _DeterministicAttentionAscendFn(Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool,
        scale: float,
        key_padding_mask: Optional[torch.Tensor],
        output_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        mask_c = key_padding_mask.contiguous() if key_padding_mask is not None else None

        out, lse = _C_npu.deterministic_attention_ascend(
            q_c, k_c, v_c, causal, float(scale), mask_c, output_fp32
        )

        ctx.save_for_backward(q_c, k_c, v_c, mask_c)
        ctx.causal = causal
        ctx.scale = scale
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor, _grad_lse: torch.Tensor):
        q, k, v, mask = ctx.saved_tensors

        dq, dk, dv = _C_npu.deterministic_attention_backward_ascend(
            grad_out.contiguous(),
            q,
            k,
            v,
            ctx.causal,
            float(ctx.scale),
            mask,
        )
        return dq, dk, dv, None, None, None, None


@torch.library.custom_op("rl_kernel::ascend_paged_decode", mutates_args=())
def _paged_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    schedule: torch.Tensor,
    scale: float,
    bnsd: bool,
) -> torch.Tensor:
    """Keep the inference-only pybind launch opaque to Dynamo."""
    return _C_npu.deterministic_paged_decode_ascend(q, k, v, schedule, scale, bnsd)


@_paged_decode.register_fake
def _paged_decode_fake(q, k, v, schedule, scale, bnsd):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


class DeterministicAttentionAscendOp:
    """Batch-invariant standard softmax attention on Ascend NPU.

    Public surface matches ``NativeAttentionOp`` / ``DeterministicAttentionOp``
    so the #108 harness can call ``forward(**inputs)`` with ``key_padding_mask``.
    Out-of-domain inputs are rejected up front (the registry-level
    ``PYTORCH_NATIVE_ATTENTION`` entry covers unavailable-kernel fallback).
    """

    def __init__(self) -> None:
        if not _NPU_EXT_AVAILABLE or not hasattr(_C_npu, "deterministic_attention_ascend"):
            raise RuntimeError(
                "deterministic_attention_ascend is not compiled into the extension. "
                "Rebuild with KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host: "
                "'pip install -e .'"
            )
        logger.info(
            "Successfully linked to precompiled _C_npu.deterministic_attention_ascend kernel."
        )

    @staticmethod
    def forward_paged_decode(q, k, v, schedule, scale, bnsd):
        return torch.ops.rl_kernel.ascend_paged_decode(
            q.contiguous(), k, v, schedule, float(scale), bnsd
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool = True,
        scale: Optional[float] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        query_start: Sequence[int] | None = None,
    ) -> torch.Tensor:
        return self.forward(
            q,
            k,
            v,
            causal=causal,
            scale=scale,
            key_padding_mask=key_padding_mask,
            query_start=query_start,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool = True,
        scale: Optional[float] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        query_start: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Harness / registry main path: return out only. Differentiable."""
        out, _lse = self.forward_with_lse(
            q,
            k,
            v,
            causal=causal,
            scale=scale,
            key_padding_mask=key_padding_mask,
            query_start=query_start,
        )
        return out

    def forward_fp32(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool = True,
        scale: Optional[float] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        query_start: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """FP32-output attention: the kernel emits the exact FP32 accumulator
        (the twin of the CUDA op's forward_fp32 composite edge)."""
        out, _lse = self.forward_with_lse(
            q,
            k,
            v,
            causal=causal,
            scale=scale,
            key_padding_mask=key_padding_mask,
            query_start=query_start,
            output_fp32=True,
        )
        return out

    def forward_with_lse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool = True,
        scale: Optional[float] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        query_start: Sequence[int] | None = None,
        output_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (out, lse) with FP32 LSE.

        For causal attention, query_start can give the physical KV index of
        each request's first query as a host sequence. By default queries
        align to the end of the stored KV width. For suffix queries with
        right-padded KV, pass each request's valid KV length minus Sq.
        """
        self._validate_inputs(q, k, v, key_padding_mask)
        resolved_scale = scale if scale is not None else (1.0 / math.sqrt(q.shape[-1]))
        sq = q.size(2)
        last_start = k.size(2) - sq
        starts = () if query_start is None else tuple(map(index, query_start))
        if query_start is not None:
            if not causal or len(starts) != q.size(0):
                raise ValueError("query_start requires causal attention and one index per request")
            if any(not 0 <= start <= last_start for start in starts):
                raise ValueError("query_start must place all query positions within the KV width")
        if all(start == last_start for start in starts):
            return _DeterministicAttentionAscendFn.apply(
                q, k, v, causal, resolved_scale, key_padding_mask, output_fp32
            )

        # The native kernel aligns queries to the end of its KV input.
        # Crop just after the last query so its causal offset is start.
        # Split once per tensor so autograd joins the disjoint batch gradients
        # without adding zeros from other groups, which can flip the sign of zero.
        groups = [(start + sq, sum(1 for _ in rows)) for start, rows in groupby(starts)]
        ends, sizes = zip(*groups, strict=True)
        queries, keys, values = (t.split(sizes) for t in (q, k, v))
        masks = (
            key_padding_mask.split(sizes) if key_padding_mask is not None else (None,) * len(sizes)
        )
        results = []
        for qi, ki, vi, mask, end in zip(queries, keys, values, masks, ends, strict=True):
            results.append(
                _DeterministicAttentionAscendFn.apply(
                    qi,
                    ki[:, :, :end],
                    vi[:, :, :end],
                    True,
                    resolved_scale,
                    None if mask is None else mask[:, :end],
                    output_fp32,
                )
            )
        if len(results) == 1:
            return results[0]
        outputs, lses = zip(*results, strict=True)
        return torch.cat(outputs), torch.cat(lses)

    @staticmethod
    def _validate_inputs(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor],
    ) -> None:
        if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
            raise ValueError(
                f"q/k/v must be 4-D [B, H, S, D], got q={tuple(q.shape)}, "
                f"k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        b, hq, _, d = q.shape
        hkv, skv = k.shape[1], k.shape[2]
        if k.shape[0] != b or v.shape[0] != b:
            raise ValueError("batch size mismatch between q/k/v")
        if v.shape[1] != hkv or v.shape[2] != skv or k.shape[3] != d or v.shape[3] != d:
            raise ValueError(
                f"k/v shape mismatch: k={tuple(k.shape)}, v={tuple(v.shape)}, "
                f"expected k/v [B={b}, Hkv, Skv, D={d}]"
            )
        if d not in _HEAD_DIMS:
            raise ValueError(f"head dim D must be 128 or 256, got {d}")
        if not hq or not hkv or hq % hkv != 0:
            raise ValueError(f"Hq={hq} and Hkv={hkv} must be positive with Hq divisible by Hkv")
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"only FP16/BF16 supported, got {q.dtype}")
        if k.dtype != q.dtype or v.dtype != q.dtype:
            raise ValueError("q, k, v must share the same dtype")
        if q.device.type != "npu" or q.device != k.device or q.device != v.device:
            raise ValueError("q, k, v must share the same NPU device")
        if key_padding_mask is not None:
            if key_padding_mask.dtype != torch.bool:
                raise ValueError("key_padding_mask must be bool")
            if key_padding_mask.device != q.device:
                raise ValueError("key_padding_mask must be on the same device as q")
            if key_padding_mask.shape != (b, skv):
                raise ValueError(
                    f"key_padding_mask must be [B, Skv]=[{b}, {skv}], "
                    f"got {tuple(key_padding_mask.shape)}"
                )
