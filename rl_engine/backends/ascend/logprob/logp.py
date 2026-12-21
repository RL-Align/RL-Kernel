# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from typing import Any, Optional

import torch

from rl_engine.backends.ascend.logprob.batch_invariant_logp import (
    _check_fallback,
    _chunk_count,
    _forward_run_record,
    _LogpRunTracking,
    _prepare_target,
    _resolve_chunk_rows,
    _run_backward_raw,
    _torch_logp_backward,
    _validate_logits_target,
    _validate_mask,
)
from rl_engine.utils.logger import logger

_C_npu: Any = None
try:
    from rl_engine import _C_npu

    _NPU_EXT_AVAILABLE = True
except ImportError:  # pragma: no cover - Ascend extension not built
    _NPU_EXT_AVAILABLE = False


def _run_fused_logp_forward(
    logits_2d: torch.Tensor,
    labels_1d: torch.Tensor,
    chunk_rows: Optional[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    num_rows = logits_2d.size(0)
    if chunk_rows is None or num_rows == 0 or chunk_rows >= num_rows:
        logp, lse = _C_npu.fused_logp_ascend_with_lse(logits_2d, labels_1d)
        return logp, lse
    logp_parts: list[torch.Tensor] = []
    lse_parts: list[torch.Tensor] = []
    for start in range(0, num_rows, chunk_rows):
        end = min(start + chunk_rows, num_rows)
        logp_chunk, lse_chunk = _C_npu.fused_logp_ascend_with_lse(
            logits_2d[start:end].contiguous(),
            labels_1d[start:end].contiguous(),
        )
        logp_parts.append(logp_chunk)
        lse_parts.append(lse_chunk)
    return torch.cat(logp_parts, dim=0), torch.cat(lse_parts, dim=0)


class _FusedLogpAscendAutograd(torch.autograd.Function):
    """Autograd bridge for the Ascend fused selected-logprob forward.

    Forward runs the deterministic Ascend C kernel and keeps the [N] FP32 LSE.
    Backward runs the deterministic fused Ascend C backward (one fixed ascending
    vocab tile scan per row, UB-resident, no full [N, V] FP32 logits workspace)
    and casts once to the input dtype. Out-of-range targets follow the fused
    forward's constant-0 semantics (zero gradient on those rows).
    """

    @staticmethod
    def forward(ctx, logits, labels, chunk_rows, run_log):
        logits_2d = logits.reshape(-1, logits.size(-1)).contiguous()
        labels_1d = labels.reshape(-1).to(device=logits.device, dtype=torch.long).contiguous()

        output, lse = _run_fused_logp_forward(logits_2d, labels_1d, chunk_rows)
        # Save original inputs so create_graph=True backward can rebuild
        # differentiable statistics instead of using the no-grad copies.
        ctx.save_for_backward(logits, labels, lse)
        ctx.input_shape = tuple(logits.shape)
        ctx.chunk_rows = chunk_rows
        ctx.run_log = run_log
        return output.reshape(logits.shape[:-1])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        logits, labels, lse = ctx.saved_tensors
        vocab_size = logits.size(-1)
        logits_2d = logits.reshape(-1, vocab_size)
        labels_flat = labels.reshape(-1)
        num_rows = logits_2d.size(0)
        if torch.is_grad_enabled():
            grad_logits = _torch_logp_backward(
                logits_2d,
                labels_flat,
                None,
                grad_output.reshape(-1).to(torch.float32),
                -100,
                True,
            )
            backward_kernel = "torch_autograd_recompute"
            backward_chunks = 1
        else:
            grad_flat = grad_output.reshape(-1).contiguous().to(torch.float32)
            grad_logits = _run_backward_raw(
                logits_2d.contiguous(),
                labels_flat.to(device=logits.device, dtype=torch.long).contiguous(),
                lse,
                grad_flat,
                -100,
                True,
                ctx.chunk_rows,
            )
            backward_kernel = "logprob_backward_ascend"
            backward_chunks = _chunk_count(num_rows, ctx.chunk_rows)
        if ctx.run_log is not None:
            ctx.run_log.update(
                {
                    "backward_kernel": backward_kernel,
                    "backward_rows": int(num_rows),
                    "backward_chunk_rows": ctx.chunk_rows,
                    "backward_chunks": backward_chunks,
                    "backward_dtype": str(logits.dtype),
                    "backward_require_target_range": True,
                }
            )
        return grad_logits.reshape(ctx.input_shape), None, None, None


class FusedLogpAscendOp(_LogpRunTracking):
    """Batch-invariant fused LogP for Ascend NPU.

    The Ascend C forward mirrors the deterministic CUDA kernel's two-pass
    (row max, then sum-exp) fp32 reduction with a fixed tile order; the
    output is fp32, matching ``DeterministicLogpCUDAOp``'s contract.
    Backward is the deterministic fused Ascend C kernel: out-of-range targets
    have zero VJP, ignored/masked rows are zero-filled without reading logits.
    """

    is_fused_logp = True
    is_batch_invariant = True

    def __init__(self):
        if not _NPU_EXT_AVAILABLE or not hasattr(_C_npu, "fused_logp_ascend"):
            raise RuntimeError(
                "fused_logp_ascend is not compiled into the extension. Rebuild with "
                "KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host: 'pip install -e .'"
            )
        if not hasattr(_C_npu, "fused_logp_ascend_with_lse"):
            raise RuntimeError(
                "fused_logp_ascend_with_lse is not compiled into the extension. Rebuild with "
                "KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host: 'pip install -e .'"
            )
        if not hasattr(_C_npu, "logprob_backward_ascend"):
            raise RuntimeError(
                "logprob_backward_ascend is not compiled into the extension. Rebuild with "
                "KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host: 'pip install -e .'"
            )
        self.op = _C_npu.fused_logp_ascend
        super().__init__()
        logger.info("Successfully linked to precompiled _C_npu.fused_logp_ascend kernel.")

    def __call__(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        *,
        mask: Optional[torch.Tensor] = None,
        chunk_rows: Optional[int] = None,
    ) -> torch.Tensor:
        return self.apply(logits, token_ids, mask=mask, chunk_rows=chunk_rows)

    def _ascend_supported(self, logits: torch.Tensor) -> bool:
        """NPU tensors only; bf16/fp16/fp32 (mirrors the CUDA kernel's gate)."""
        return (
            logits.device.type == "npu"
            and logits.is_contiguous()
            and logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        )

    @staticmethod
    def _fallback(logits: torch.Tensor, target: torch.Tensor, fp32: bool) -> torch.Tensor:
        from rl_engine.reference.definitions import selected_logprobs_reference

        target = target.reshape(logits.shape[:-1])
        valid = (target >= 0) & (target < logits.size(-1))
        # Sanitize before log_softmax so ignored NaNs cannot leak into its VJP.
        safe_logits = torch.where(valid.unsqueeze(-1), logits.float(), 0.0)
        return selected_logprobs_reference(
            safe_logits, target, mask=valid, output_dtype=torch.float32 if fp32 else logits.dtype
        )

    def apply(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        *,
        mask: Optional[torch.Tensor] = None,
        chunk_rows: Optional[int] = None,
    ) -> torch.Tensor:
        return self._apply(logits, token_ids, mask=mask, chunk_rows=chunk_rows, fp32=False)

    def apply_fp32(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        *,
        mask: Optional[torch.Tensor] = None,
        chunk_rows: Optional[int] = None,
    ) -> torch.Tensor:
        return self._apply(logits, token_ids, mask=mask, chunk_rows=chunk_rows, fp32=True)

    def _apply(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        *,
        mask: Optional[torch.Tensor],
        chunk_rows: Optional[int],
        fp32: bool,
    ) -> torch.Tensor:
        _validate_logits_target(logits, token_ids)
        mask = _validate_mask(mask, logits, token_ids)
        chunk_rows = _resolve_chunk_rows(chunk_rows)
        effective_target = _prepare_target(logits, token_ids, -100, mask, False)

        # The model feeds non-contiguous slices (e.g. score_logits[:, :-1]);
        # materialize them so the batch-invariant Ascend kernel runs instead
        # of the native fallback, whose per-row numerics can depend on the
        # batch layout (the B1-vs-BN singleton invariance requires the
        # kernel path everywhere).
        logits = logits.contiguous()
        record = self._start_run()
        rows = effective_target.numel()
        if not self._ascend_supported(logits):
            _check_fallback(logits)
            record.update(_forward_run_record(rows, chunk_rows, logits.dtype, "native_fallback"))
            if chunk_rows is None or chunk_rows >= rows:
                return self._fallback(logits, effective_target, fp32)
            blocks = logits.view(rows, -1).split(chunk_rows)
            labels = effective_target.split(chunk_rows)
            return torch.cat(
                [self._fallback(x, t, fp32) for x, t in zip(blocks, labels, strict=True)]
            ).reshape(logits.shape[:-1])

        train = torch.is_grad_enabled() and logits.requires_grad
        kernel = "fused_logp_ascend_with_lse" if train else "fused_logp_ascend"
        record.update(_forward_run_record(rows, chunk_rows, logits.dtype, kernel))
        if train:
            return _FusedLogpAscendAutograd.apply(logits, effective_target, chunk_rows, record)

        x = logits.reshape(rows, logits.size(-1))
        if chunk_rows is None or chunk_rows >= rows:
            output = self.op(x, effective_target)
        else:
            output = torch.cat(
                [
                    self.op(
                        x[start : start + chunk_rows], effective_target[start : start + chunk_rows]
                    )
                    for start in range(0, rows, chunk_rows)
                ]
            )
        return output.reshape(logits.shape[:-1])
