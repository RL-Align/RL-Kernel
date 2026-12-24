# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from threading import local
from typing import Any, Optional

import torch

from rl_engine.runtime.policy import strict_contract_enabled
from rl_engine.utils.logger import logger

_C_npu: Any = None
try:
    from rl_engine import _C_npu

    _NPU_EXT_AVAILABLE = True
except ImportError:  # pragma: no cover - Ascend extension not built
    _NPU_EXT_AVAILABLE = False

_ASCEND_DTYPES = (torch.bfloat16, torch.float32)


def _ascend_supported(logits: torch.Tensor) -> bool:
    """Whether the Ascend C forward can run these logits directly.

    NPU tensors only, bf16/fp32 only (mirrors the SM90 kernel's dtype gate).
    """
    return logits.device.type == "npu" and logits.dtype in _ASCEND_DTYPES


def _fallback_op():
    """Portable op for inputs the Ascend forward cannot take.

    Triton rejects non-CUDA devices, so on NPU the only fallback is native.
    """
    from rl_engine.reference.logprob.batch_invariant_logp import NativeBatchInvariantLogpOp

    return NativeBatchInvariantLogpOp()


def _check_fallback(logits):
    if logits.device.type == "npu" and strict_contract_enabled():
        raise RuntimeError(f"strict Ascend logprob does not support {logits.dtype}")


def _native_with_lse(logits, target, ignore_index, chunk_rows):
    """Isolate inactive non-finite rows while preserving their diagnostic LSE."""
    _check_fallback(logits)
    op = _fallback_op()
    x = logits.reshape(-1, logits.size(-1))
    step = chunk_rows or max(1, len(target))
    outputs, statistics = [], []
    for block, labels in zip(x.split(step), target.split(step), strict=True):
        active = labels != ignore_index
        # Center before the native subtraction, including at offsets such as
        # 1e8 where adding log(sum_exp) to the maximum loses all low bits.
        offset = block.detach().amax(-1).float()
        unsafe = ~active & ~torch.isfinite(offset)
        center = offset.masked_fill(unsafe, 0)
        safe = block.masked_fill(unsafe[:, None], 0).float() - center[:, None]
        # The unchecked batch-invariant kernel uses selected=0 for a miss.
        miss = active & ((labels < 0) | (labels >= x.size(1)))
        logp, lse = op.forward_with_lse(
            safe, labels.masked_fill(miss, ignore_index), ignore_index=ignore_index, validate=False
        )
        lse = torch.where(unsafe, offset, lse + center)
        outputs.append(torch.where(miss, -lse, logp))
        statistics.append(lse)
    shape = logits.shape[:-1]
    return torch.cat(outputs).reshape(shape), torch.cat(statistics).reshape(shape)


def _batch_invariant_logp_backward(
    logits_2d: torch.Tensor,
    target_1d: torch.Tensor,
    lse: torch.Tensor,
    grad_flat: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    """Compute onehot - softmax using one full-size FP32 workspace.

    Legacy full-workspace formula retained for CPU regression tests and as the
    full-vs-chunked reference baseline; the Ascend NPU hot path uses
    ``logprob_backward_ascend`` (no GM workspace, see ``_run_backward_raw``).
    """
    valid = target_1d != ignore_index
    safe_target = torch.where(valid, target_1d, torch.zeros_like(target_1d))

    grad = torch.empty_like(logits_2d, dtype=torch.float32)
    grad.copy_(logits_2d)
    grad.sub_(lse.unsqueeze(1)).exp_().neg_()
    grad.scatter_add_(
        1,
        safe_target.unsqueeze(1),
        valid.to(dtype=grad.dtype).unsqueeze(1),
    )
    grad.mul_((grad_flat * valid).unsqueeze(1))
    return grad.to(logits_2d.dtype)


def _logp_backward_valid(
    target_1d: torch.Tensor,
    vocab_size: int,
    ignore_index: int,
    require_target_range: bool,
) -> torch.Tensor:
    valid = target_1d != ignore_index
    if require_target_range:
        valid = valid & (target_1d >= 0) & (target_1d < vocab_size)
    return valid


def _torch_logp_backward(
    logits_2d: torch.Tensor,
    target_1d: torch.Tensor,
    lse: Optional[torch.Tensor],
    grad_flat: torch.Tensor,
    ignore_index: int,
    require_target_range: bool,
) -> torch.Tensor:
    """Row-local VJP in PyTorch, keeping graph edges when grad is enabled.

    Used for the create_graph=True / double-backward path and the non-Ascend
    fallback with an explicit ``lse``; same formula as the Ascend C kernel.
    """
    vocab_size = logits_2d.size(-1)
    target_flat = target_1d.reshape(-1)
    valid = _logp_backward_valid(target_flat, vocab_size, ignore_index, require_target_range)
    hit = valid & (target_flat >= 0) & (target_flat < vocab_size)
    x = logits_2d.to(torch.float32)
    x_safe = torch.where(valid.unsqueeze(1), x, torch.zeros_like(x))
    if lse is None:
        probs = torch.softmax(x_safe, dim=-1)
    else:
        saved = torch.where(valid, lse.reshape(-1), 0.0).unsqueeze(1)
        offset = x_safe.amax(dim=-1, keepdim=True).detach()
        centered = x_safe - offset
        norm = torch.logsumexp(centered, dim=-1, keepdim=True)
        recover = (saved.abs() >= 16) & (saved == offset + norm.detach())
        # Keep the supplied value. A detached statistic needs the row-normalizer
        # derivative, while a live statistic already carries its own graph.
        if saved.requires_grad:
            norm = norm.detach() + (saved - saved.detach())
        else:
            saved = saved + (norm - norm.detach())
        probs = torch.exp(torch.where(recover, centered - norm, x_safe - saved))
    safe_target = torch.where(hit, target_flat, torch.zeros_like(target_flat))
    onehot = torch.zeros_like(x_safe).scatter(
        1, safe_target.unsqueeze(1), hit.to(x_safe.dtype).unsqueeze(1)
    )
    upstream = torch.where(valid, grad_flat.reshape(-1).float(), 0.0)
    grad = upstream.unsqueeze(1) * (onehot - probs)
    grad = torch.where(valid.unsqueeze(1), grad, torch.zeros_like(grad))
    return grad.to(logits_2d.dtype).reshape(logits_2d.shape)


def _validate_logits_target(logits: torch.Tensor, target_ids: torch.Tensor) -> None:
    if logits.dim() < 2:
        raise ValueError(
            f"logits must be at least 2-D ([*lead, V]), got shape {tuple(logits.shape)}"
        )
    if logits.size(-1) <= 0:
        raise ValueError(f"vocab size must be positive, got logits shape {tuple(logits.shape)}")
    if logits.shape[:-1] != target_ids.shape:
        raise ValueError(
            f"logits leading shape {tuple(logits.shape[:-1])} must match "
            f"target_ids shape {tuple(target_ids.shape)}"
        )


def _validate_mask(mask: Optional[torch.Tensor], logits: torch.Tensor, target_ids: torch.Tensor):
    if mask is None:
        return None
    if not isinstance(mask, torch.Tensor):
        raise ValueError(f"mask must be a torch.Tensor or None, got {type(mask).__name__}")
    if mask.shape != target_ids.shape:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} must match target_ids shape "
            f"{tuple(target_ids.shape)} (broadcast masks are not supported)"
        )
    if mask.dtype is not torch.bool:
        raise ValueError(f"mask must have dtype torch.bool, got {mask.dtype}")
    if mask.device != logits.device:
        raise ValueError(f"mask device {mask.device} must match logits device {logits.device}")
    return mask


def _resolve_chunk_rows(chunk_rows: Optional[int]) -> Optional[int]:
    if chunk_rows is None:
        return None
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be a positive integer or None, got {chunk_rows!r}")
    return chunk_rows


def _prepare_target(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    ignore_index: int,
    mask: Optional[torch.Tensor],
    validate: bool,
) -> torch.Tensor:
    """Validate target/mask values and return the 1-D effective target.

    Explicit mask semantics follow ``LogprobContract.MaskSpec`` and
    ``logprob_comparison._validate_inputs``: the mask is the active-token
    authority, inactive rows may carry any target value (including invalid ids)
    and are rewritten to ``ignore_index`` for the kernel, active rows must not
    hold ``ignore_index`` and (when ``validate=True``) must lie in ``[0, V)``.
    """
    vocab_size = logits.size(-1)
    if target_ids.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    ):
        raise TypeError("target_ids must have an integer dtype")
    if target_ids.device.type != "cpu" and target_ids.device != logits.device:
        raise ValueError("target_ids must be on CPU or the logits device")
    if target_ids.device == logits.device and target_ids.dtype is torch.long:
        target_1d = target_ids.reshape(-1)
    else:
        target_1d = target_ids.reshape(-1).to(device=logits.device, dtype=torch.long)
    if mask is None:
        if validate:
            valid_targets = target_1d[target_1d != ignore_index]
            if valid_targets.numel() > 0 and (
                (valid_targets < 0).any() or (valid_targets >= vocab_size).any()
            ):
                bad = valid_targets[(valid_targets < 0) | (valid_targets >= vocab_size)]
                raise ValueError(
                    f"target_ids contains values outside [0, {vocab_size}): {bad.tolist()}"
                )
        return target_1d if target_1d.is_contiguous() else target_1d.contiguous()

    active = mask.reshape(-1).to(dtype=torch.bool)
    if validate:
        active_targets = target_1d[active]
        if active_targets.numel() > 0 and (active_targets == ignore_index).any():
            raise ValueError("active target_ids cannot equal ignore_index")
        if active_targets.numel() > 0 and (
            (active_targets < 0).any() or (active_targets >= vocab_size).any()
        ):
            bad = active_targets[(active_targets < 0) | (active_targets >= vocab_size)]
            raise ValueError(
                f"active target_ids contains values outside [0, {vocab_size}): {bad.tolist()}"
            )
    inactive_target = torch.full_like(target_1d, int(ignore_index))
    return torch.where(active, target_1d, inactive_target).contiguous()


def _chunk_count(num_rows: int, chunk_rows: Optional[int]) -> int:
    if chunk_rows is None or num_rows == 0 or chunk_rows >= num_rows:
        return 1
    return (num_rows + chunk_rows - 1) // chunk_rows


def _forward_run_record(
    num_rows: int,
    chunk_rows: Optional[int],
    dtype: torch.dtype,
    kernel: str = "batch_invariant_logp_ascend",
) -> dict[str, Any]:
    return {
        "forward_kernel": kernel,
        "forward_rows": int(num_rows),
        "forward_chunk_rows": chunk_rows,
        "forward_chunks": _chunk_count(num_rows, chunk_rows),
        "forward_dtype": str(dtype),
    }


def _backward_run_record(
    kernel: str,
    num_rows: int,
    chunk_rows: Optional[int],
    dtype: torch.dtype,
    require_target_range: bool,
    chunks: Optional[int] = None,
) -> dict[str, Any]:
    return {
        "backward_kernel": kernel,
        "backward_rows": int(num_rows),
        "backward_chunk_rows": chunk_rows,
        "backward_chunks": (_chunk_count(num_rows, chunk_rows) if chunks is None else chunks),
        "backward_dtype": str(dtype),
        "backward_require_target_range": bool(require_target_range),
    }


def _run_forward_raw(
    logits_2d: torch.Tensor,
    target_1d: torch.Tensor,
    ignore_index: int,
    chunk_rows: Optional[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    num_rows = logits_2d.size(0)
    if chunk_rows is None or num_rows == 0 or chunk_rows >= num_rows:
        logp, lse = _C_npu.batch_invariant_logp_ascend(logits_2d, target_1d, int(ignore_index))
        return logp, lse
    logp_parts: list[torch.Tensor] = []
    lse_parts: list[torch.Tensor] = []
    for start in range(0, num_rows, chunk_rows):
        end = min(start + chunk_rows, num_rows)
        logp_chunk, lse_chunk = _C_npu.batch_invariant_logp_ascend(
            logits_2d[start:end].contiguous(),
            target_1d[start:end].contiguous(),
            int(ignore_index),
        )
        logp_parts.append(logp_chunk)
        lse_parts.append(lse_chunk)
    return torch.cat(logp_parts, dim=0), torch.cat(lse_parts, dim=0)


def _run_backward_raw(
    logits_2d: torch.Tensor,
    target_1d: torch.Tensor,
    lse: torch.Tensor,
    grad_flat: torch.Tensor,
    ignore_index: int,
    require_target_range: bool,
    chunk_rows: Optional[int],
) -> torch.Tensor:
    """Run the deterministic fused Ascend C backward over all rows or row chunks.

    Each row is reduced independently over a fixed ascending vocab tile order;
    chunking over rows only changes block assignment, never a row's instruction
    sequence or numeric grouping. ``out`` is the required input-gradient tensor
    itself (their dtype); no full-size FP32 workspace is allocated.
    """
    num_rows = logits_2d.size(0)
    if chunk_rows is None or num_rows == 0 or chunk_rows >= num_rows:
        return _C_npu.logprob_backward_ascend(
            logits_2d,
            target_1d,
            lse,
            grad_flat,
            int(ignore_index),
            bool(require_target_range),
            None,
        )
    grad_logits = torch.empty_like(logits_2d)
    for start in range(0, num_rows, chunk_rows):
        end = min(start + chunk_rows, num_rows)
        _C_npu.logprob_backward_ascend(
            logits_2d[start:end].contiguous(),
            target_1d[start:end].contiguous(),
            lse[start:end].contiguous(),
            grad_flat[start:end].contiguous(),
            int(ignore_index),
            bool(require_target_range),
            grad_logits[start:end],
        )
    return grad_logits


class _BatchInvariantLogpAscendFunction(torch.autograd.Function):
    # Autograd wrapper: Ascend C forward + deterministic fused Ascend C backward.
    # The forward saves only the [N] FP32 LSE; backward streams logits through
    # UB tiles and writes dlogits directly, so no [N, V] FP32 workspace exists.

    @staticmethod
    def forward(ctx, logits, target_1d, ignore_index, chunk_rows, run_log):
        lead_shape = logits.shape[:-1]
        vocab_size = logits.size(-1)

        logits_2d = logits.reshape(-1, vocab_size).contiguous()
        target_flat = target_1d.reshape(-1).to(device=logits.device, dtype=torch.long)

        logp, lse = _run_forward_raw(logits_2d, target_flat, ignore_index, chunk_rows)
        if run_log is not None:
            run_log.update(_forward_run_record(logits_2d.size(0), chunk_rows, logits.dtype))

        # Save the original input tensors, not the no-grad reshape copies, so a
        # create_graph=True backward can rebuild differentiable statistics.
        ctx.save_for_backward(logits, target_1d, lse)
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_rows = chunk_rows
        ctx.lead_shape = lead_shape
        ctx.vocab_size = vocab_size
        ctx.run_log = run_log
        return logp.reshape(lead_shape)

    @staticmethod
    def backward(ctx, grad_output):
        logits, target_1d, lse = ctx.saved_tensors
        vocab_size = ctx.vocab_size
        logits_2d = logits.reshape(-1, vocab_size)
        target_flat = target_1d.reshape(-1)
        num_rows = logits_2d.size(0)

        if torch.is_grad_enabled():
            grad_logits = _torch_logp_backward(
                logits_2d,
                target_flat,
                None,
                grad_output.reshape(-1).to(torch.float32),
                ctx.ignore_index,
                False,
            )
            record = _backward_run_record(
                "torch_autograd_recompute",
                num_rows,
                ctx.chunk_rows,
                logits.dtype,
                False,
                chunks=1,
            )
        else:
            grad_flat = grad_output.reshape(-1).contiguous().to(torch.float32)
            grad_logits = _run_backward_raw(
                logits_2d.contiguous(),
                target_flat.contiguous(),
                lse,
                grad_flat,
                ctx.ignore_index,
                False,
                ctx.chunk_rows,
            )
            record = _backward_run_record(
                "logprob_backward_ascend",
                num_rows,
                ctx.chunk_rows,
                logits.dtype,
                False,
            )
        if ctx.run_log is not None:
            ctx.run_log.update(record)

        grad_logits = grad_logits.reshape(ctx.lead_shape + (vocab_size,))
        return grad_logits, None, None, None, None


class _LogpRunTracking:
    """Keep each autograd context's record independent of later calls."""

    def __init__(self) -> None:
        self._runs = local()

    @property
    def last_run(self) -> dict[str, Any]:
        return getattr(self._runs, "latest", {})

    def _start_run(self) -> dict[str, Any]:
        record: dict[str, Any] = {}
        self._runs.latest = record
        return record


class BatchInvariantLogpAscendOp(_LogpRunTracking):
    # Ascend C batch-invariant selected-token log-probability (forward kernel +
    # deterministic fused backward).

    is_batch_invariant = True

    def __init__(self) -> None:
        if not _NPU_EXT_AVAILABLE or not hasattr(_C_npu, "batch_invariant_logp_ascend"):
            raise RuntimeError(
                "batch_invariant_logp_ascend is not compiled into the extension. Rebuild with "
                "KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host: 'pip install -e .'"
            )
        if not hasattr(_C_npu, "logprob_backward_ascend"):
            raise RuntimeError(
                "logprob_backward_ascend is not compiled into the extension. Rebuild with "
                "KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host: 'pip install -e .'"
            )
        super().__init__()
        logger.info("Successfully linked to precompiled _C_npu.batch_invariant_logp_ascend kernel.")

    def __call__(
        self,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        ignore_index: int = -100,
        *,
        validate: bool = False,
        mask: Optional[torch.Tensor] = None,
        chunk_rows: Optional[int] = None,
    ) -> torch.Tensor:
        return self.apply(
            logits,
            target_ids,
            ignore_index=ignore_index,
            validate=validate,
            mask=mask,
            chunk_rows=chunk_rows,
        )

    def apply(
        self,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        ignore_index: int = -100,
        *,
        validate: bool = False,
        mask: Optional[torch.Tensor] = None,
        chunk_rows: Optional[int] = None,
    ) -> torch.Tensor:
        _validate_logits_target(logits, target_ids)
        mask = _validate_mask(mask, logits, target_ids)
        chunk_rows = _resolve_chunk_rows(chunk_rows)
        effective_target = _prepare_target(logits, target_ids, ignore_index, mask, validate)

        if not _ascend_supported(logits):
            self._start_run().update(
                {
                    "forward_kernel": "native_fallback",
                    "forward_chunk_rows": chunk_rows,
                    "forward_chunks": _chunk_count(effective_target.numel(), chunk_rows),
                    "forward_rows": logits.numel() // logits.size(-1),
                    "forward_dtype": str(logits.dtype),
                }
            )
            return _native_with_lse(logits, effective_target, ignore_index, chunk_rows)[0]

        logits = logits.contiguous()
        if not torch.is_grad_enabled() or not logits.requires_grad:
            logits_2d = logits.reshape(-1, logits.size(-1)).contiguous()
            target_flat = effective_target.contiguous()
            logp, _ = _run_forward_raw(logits_2d, target_flat, ignore_index, chunk_rows)
            self._start_run().update(
                _forward_run_record(logits_2d.size(0), chunk_rows, logits.dtype)
            )
            return logp.reshape(logits.shape[:-1])
        return _BatchInvariantLogpAscendFunction.apply(
            logits, effective_target, ignore_index, chunk_rows, self._start_run()
        )

    def forward_with_lse(
        self,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        ignore_index: int = -100,
        *,
        validate: bool = False,
        mask: Optional[torch.Tensor] = None,
        chunk_rows: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return selected logprob and FP32 vocab-domain LSE (both [*lead]).

        Inactive rows have selected logp 0.0; LSE is computed for every row
        (including inactive rows) with the same fixed vocab tile order.
        """
        _validate_logits_target(logits, target_ids)
        mask = _validate_mask(mask, logits, target_ids)
        chunk_rows = _resolve_chunk_rows(chunk_rows)
        effective_target = _prepare_target(logits, target_ids, ignore_index, mask, validate)
        lead_shape = logits.shape[:-1]
        vocab_size = logits.size(-1)

        if not _ascend_supported(logits):
            logp, lse = _native_with_lse(logits, effective_target, ignore_index, chunk_rows)
            self._start_run().update(
                {
                    "forward_kernel": "native_fallback",
                    "forward_chunk_rows": chunk_rows,
                    "forward_chunks": _chunk_count(effective_target.numel(), chunk_rows),
                    "forward_rows": int(logits.numel() // vocab_size),
                    "forward_dtype": str(logits.dtype),
                }
            )
            return logp, lse

        logits_2d = logits.reshape(-1, vocab_size).contiguous()
        target_flat = effective_target.contiguous()
        logp, lse = _run_forward_raw(logits_2d, target_flat, ignore_index, chunk_rows)
        self._start_run().update(_forward_run_record(logits_2d.size(0), chunk_rows, logits.dtype))
        return logp.reshape(lead_shape), lse.reshape(lead_shape)

    def backward_chunked(
        self,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        grad_logp: torch.Tensor,
        *,
        lse: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        validate: bool = False,
        mask: Optional[torch.Tensor] = None,
        chunk_rows: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute dlogits with optional row chunks and differentiable PyTorch fallback.

        ``grad_logp`` is the upstream gradient on selected logp, shaped like
        ``target_ids``. If ``lse`` is omitted it is computed by the same forward
        path (with the same ``chunk_rows`` setting). Semantics match the
        autograd backward: inactive rows return exact zeros.
        """
        _validate_logits_target(logits, target_ids)
        mask = _validate_mask(mask, logits, target_ids)
        chunk_rows = _resolve_chunk_rows(chunk_rows)
        if grad_logp.shape != target_ids.shape:
            raise ValueError(
                f"grad_logp shape {tuple(grad_logp.shape)} must match target_ids shape "
                f"{tuple(target_ids.shape)}"
            )
        if lse is not None and lse.shape != target_ids.shape:
            raise ValueError(
                f"lse shape {tuple(lse.shape)} must match target_ids shape "
                f"{tuple(target_ids.shape)}"
            )
        for name, value in (("grad_logp", grad_logp), ("lse", lse)):
            if value is not None:
                if value.device != logits.device:
                    raise ValueError(f"{name} must be on the logits device")
                if not value.is_floating_point():
                    raise TypeError(f"{name} must have a floating-point dtype")
        effective_target = _prepare_target(logits, target_ids, ignore_index, mask, validate)
        lead_shape = logits.shape[:-1]
        vocab_size = logits.size(-1)
        target_flat = effective_target.reshape(-1)
        needs_grad = torch.is_grad_enabled() and (
            logits.requires_grad
            or grad_logp.requires_grad
            or (lse is not None and lse.requires_grad)
        )

        if not _ascend_supported(logits):
            _check_fallback(logits)
        if needs_grad or not _ascend_supported(logits):
            logits_2d = logits.reshape(-1, vocab_size)
            grad_flat = grad_logp.reshape(-1).to(device=logits.device, dtype=torch.float32)
            if lse is None and _ascend_supported(logits):
                # Match the saved statistic bit-for-bit, including row chunking.
                with torch.no_grad():
                    _, lse = _run_forward_raw(
                        logits_2d.contiguous(), target_flat, ignore_index, chunk_rows
                    )
            saved = None if lse is None else lse.reshape(-1).to(logits.device, torch.float32)
            step = chunk_rows or max(1, len(target_flat))
            if step >= len(target_flat):
                grad_logits = _torch_logp_backward(
                    logits_2d, target_flat, saved, grad_flat, int(ignore_index), False
                )
            else:
                grad_logits = torch.empty_like(logits_2d, memory_format=torch.contiguous_format)
                for start in range(0, len(target_flat), step):
                    rows = slice(start, start + step)
                    grad_logits[rows] = _torch_logp_backward(
                        logits_2d[rows],
                        target_flat[rows],
                        None if saved is None else saved[rows],
                        grad_flat[rows],
                        int(ignore_index),
                        False,
                    )
            self._start_run().update(
                _backward_run_record(
                    "torch_autograd_recompute" if needs_grad else "native_fallback",
                    logits_2d.size(0),
                    chunk_rows,
                    logits.dtype,
                    False,
                )
            )
            return grad_logits.reshape(lead_shape + (vocab_size,))

        logits_2d = logits.reshape(-1, vocab_size).contiguous()
        target_flat = target_flat.contiguous()
        grad_flat = grad_logp.reshape(-1).to(device=logits.device, dtype=torch.float32)
        if lse is None:
            _, lse_tensor = _run_forward_raw(logits_2d, target_flat, ignore_index, chunk_rows)
        else:
            lse_tensor = lse.reshape(-1).to(device=logits.device, dtype=torch.float32)
        grad_logits_2d = _run_backward_raw(
            logits_2d,
            target_flat,
            lse_tensor.contiguous(),
            grad_flat.contiguous(),
            int(ignore_index),
            False,
            chunk_rows,
        )
        self._start_run().update(
            _backward_run_record(
                "logprob_backward_ascend",
                logits_2d.size(0),
                chunk_rows,
                logits_2d.dtype,
                False,
            )
        )
        return grad_logits_2d.reshape(lead_shape + (vocab_size,))
