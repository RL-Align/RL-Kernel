# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import os

import torch

from rl_engine.backends.cuda.logprob._deterministic_autograd import logp as _deterministic_logp
from rl_engine.backends.cuda.logprob._deterministic_autograd import needs_ad as _needs_ad
from rl_engine.backends.cuda.logprob._deterministic_autograd import (
    require as _require_deterministic_symbols,
)
from rl_engine.backends.cuda.logprob._deterministic_autograd import selection as _selection
from rl_engine.backends.cuda.logprob._deterministic_autograd import (
    storage_tensor as _storage_tensor,
)
from rl_engine.backends.cuda.logprob.online_memory import check_online_logp_inputs
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.utils.logger import logger

# FP32 elements per backward row chunk (512 MiB each; upcast + softmax keep two alive).
# Smaller chunks cost launch overhead: 2^24 is ~30% slower than unchunked at 32k x 152k.
FUSED_LOGP_BWD_CHUNK_ELEMS = 1 << 27


def fused_logp_backward_rows_per_chunk(
    vocab: int, chunk_elems: int = FUSED_LOGP_BWD_CHUNK_ELEMS
) -> int:
    """Rows of FP32 softmax workspace the chunked backward materializes at once."""
    return max(1, chunk_elems // max(vocab, 1))


def fused_logp_backward_chunked(
    logits: torch.Tensor,
    labels: torch.Tensor,
    grad_output: torch.Tensor,
    out_dtype: torch.dtype,
    chunk_elems: int = FUSED_LOGP_BWD_CHUNK_ELEMS,
) -> torch.Tensor:
    """Row-chunked ``dlogits = -grad * (softmax - one_hot(target))``.

    The FP32 workspace is bounded by ``chunk_elems`` instead of growing with
    ``N * V``, so 8k-32k token rows at 150k+ vocab do not allocate tens of GB
    of transient softmax.  Each row is computed independently, so the result is
    bitwise identical for any chunk size.  Rows whose target is outside
    ``[0, V)`` have a constant forward output of zero and get a zero gradient.
    """
    n_rows, vocab = logits.shape
    # The fused binding rejects these; without the checks a length-1 grad would broadcast.
    if grad_output.numel() != n_rows:
        raise ValueError(f"grad_output length {grad_output.numel()} != {n_rows} logits rows")
    if labels.numel() != n_rows:
        raise ValueError(f"labels length {labels.numel()} != {n_rows} logits rows")
    grad_logits = torch.empty((n_rows, vocab), device=logits.device, dtype=out_dtype)
    neg_grad = -grad_output.reshape(-1).float()
    valid = (labels >= 0) & (labels < vocab)
    safe_labels = torch.where(valid, labels, torch.zeros_like(labels))
    one_hot_scale = valid.float()
    rows_per_chunk = fused_logp_backward_rows_per_chunk(vocab, chunk_elems)
    for r0 in range(0, n_rows, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, n_rows)
        probs = torch.softmax(logits[r0:r1].float(), dim=-1)
        rows = torch.arange(r1 - r0, device=logits.device)
        probs[rows, safe_labels[r0:r1]] -= one_hot_scale[r0:r1]
        probs.mul_((neg_grad[r0:r1] * one_hot_scale[r0:r1]).unsqueeze(1))
        # Multiplication by zero does not clear NaNs from fully masked rows.
        probs.masked_fill_(~valid[r0:r1].unsqueeze(1), 0)
        grad_logits[r0:r1].copy_(probs)
        del probs  # keep at most two FP32 chunks (upcast + softmax) alive
    return grad_logits


class _FusedLogpAutograd(torch.autograd.Function):
    """Autograd bridge for the generic CUDA selected-logprob forward.

    The VJP is row-local: ``dlogits = grad * (one_hot(target) - softmax)``.
    It runs in FP32 on CUDA and casts only the final input VJP to the BF16
    execution dtype.  There is no cross-token reduction or borrowed Triton
    candidate, so Batch/Chunk layout cannot change the result.  Builds with
    ``_C.fused_logp_backward`` on CUDA compute it in one kernel that reuses the
    forward's max / sum-exp reductions and needs no workspace. Older builds
    and ROCm use the bounded row-chunked FP32 path until the fused backward
    has been validated on ROCm.
    """

    @staticmethod
    def forward(ctx, logits: torch.Tensor, token_ids: torch.Tensor, backend):
        logits_2d = logits.reshape(-1, logits.size(-1)).contiguous()
        labels = token_ids.reshape(-1).to(device=logits.device, dtype=torch.long).contiguous()
        output = backend.fused_logp(logits_2d, labels)
        ctx.save_for_backward(logits_2d, labels)
        ctx.backend = backend
        ctx.input_shape = tuple(logits.shape)
        ctx.input_dtype = logits.dtype
        return output.reshape(logits.shape[:-1])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Return ``dlogits`` in the input shape and ``None`` for ``token_ids`` and ``backend``.

        Uses ``backend.fused_logp_backward`` on MUSA devices or non-ROCm builds that provide it,
        otherwise ``fused_logp_backward_chunked`` in the input dtype.
        """
        logits, labels = ctx.saved_tensors
        if logits.device.type == "musa" and hasattr(ctx.backend, "fused_logp_backward"):
            grad = ctx.backend.fused_logp_backward(
                logits,
                labels,
                grad_output.reshape(-1).contiguous(),
            )
            return grad.reshape(ctx.input_shape), None, None

        if torch.version.hip is None and hasattr(ctx.backend, "fused_logp_backward"):
            grad_1d = grad_output.reshape(-1).float().contiguous()
            grad = ctx.backend.fused_logp_backward(logits, labels, grad_1d)
        else:
            grad = fused_logp_backward_chunked(logits, labels, grad_output, ctx.input_dtype)
        return grad.reshape(ctx.input_shape), None, None


class FusedLogpSM90Op:
    """TMA-accelerated Fused LogP for SM90+ cards."""

    is_fused_logp = True

    def __init__(self):
        if not _EXT_AVAILABLE or not hasattr(_C, "fused_logp_sm90"):
            raise RuntimeError(
                "TMA Fused LogP kernel is not compiled or unsupported on this card architecture. "
                "Please rebuild extension using 'pip install -e .'"
            )
        self.op = _C.fused_logp_sm90
        self._fallback = None
        logger.info("Successfully linked to precompiled _C.fused_logp_sm90 kernel.")

    def __call__(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.apply(logits, labels)

    def _fallback_op(self):
        if self._fallback is None:
            self._fallback = FusedLogpGenericOp()
        return self._fallback

    def _can_use_sm90(self, logits: torch.Tensor) -> bool:
        return (
            os.getenv("RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP") == "1"
            and logits.dim() == 2
            and logits.dtype == torch.bfloat16
            and logits.is_contiguous()
        )

    def apply(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if not self._can_use_sm90(logits):
            return self._fallback_op().apply(logits, labels)
        labels_fused = labels.to(device=logits.device, dtype=torch.int32).contiguous()
        return self.op(logits, labels_fused)

    def apply_fp32(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        return self._fallback_op().apply_fp32(logits, token_ids)

    def out(
        self, logits: torch.Tensor, token_ids: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        return self._fallback_op().out(logits, token_ids, output)

    def indexed_out(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        row_indices: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        return self._fallback_op().indexed_out(logits, token_ids, row_indices, output)

    def indexed_fp32(
        self, logits: torch.Tensor, token_ids: torch.Tensor, row_indices: torch.Tensor
    ) -> torch.Tensor:
        return self._fallback_op().indexed_fp32(logits, token_ids, row_indices)

    def online_out(
        self, logits: torch.Tensor, token_ids: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        return self._fallback_op().online_out(logits, token_ids, output)

    def online_fp32(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        return self._fallback_op().online_fp32(logits, token_ids)

    def online_indexed_out(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        row_indices: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        return self._fallback_op().online_indexed_out(logits, token_ids, row_indices, output)

    def online_indexed_fp32(
        self, logits: torch.Tensor, token_ids: torch.Tensor, row_indices: torch.Tensor
    ) -> torch.Tensor:
        return self._fallback_op().online_indexed_fp32(logits, token_ids, row_indices)


class FusedLogpGenericOp:
    """Generic custom CUDA fallback Fused LogP with RL variants."""

    is_fused_logp = True

    def __init__(self):
        if not _EXT_AVAILABLE or not hasattr(_C, "fused_logp"):
            raise RuntimeError("Base custom kernel 'fused_logp' is unavailable.")
        self._backend = _C
        self.op = self._backend.fused_logp
        logger.info("Successfully linked to precompiled _C.fused_logp fallback kernel.")

    def __call__(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        return self.apply(logits, token_ids)

    def _prepare_inputs(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Size]:
        orig_shape = logits.shape[:-1]
        logits_2d = logits.reshape(-1, logits.size(-1))
        token_ids_1d = token_ids.reshape(-1).to(device=logits.device, dtype=torch.long).contiguous()
        return logits_2d, token_ids_1d, orig_shape

    def _prepare_output(self, output: torch.Tensor, orig_shape: torch.Size) -> torch.Tensor:
        if output.shape != orig_shape:
            raise ValueError(
                f"output shape {tuple(output.shape)} must match logits leading shape "
                f"{tuple(orig_shape)}"
            )
        return output.view(-1)

    def _prepare_indices(self, row_indices: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        return row_indices.reshape(-1).to(device=logits.device, dtype=torch.long).contiguous()

    def apply(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        return _FusedLogpAutograd.apply(logits, token_ids, self._backend)

    def apply_fp32(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        logits_2d, token_ids_1d, orig_shape = self._prepare_inputs(logits, token_ids)
        results = self._backend.fused_logp_forward_fp32(logits_2d, token_ids_1d)
        return results.view(orig_shape)

    def out(
        self, logits: torch.Tensor, token_ids: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        logits_2d, token_ids_1d, orig_shape = self._prepare_inputs(logits, token_ids)
        output_1d = self._prepare_output(output, orig_shape)
        results = self._backend.fused_logp_forward_out(logits_2d, token_ids_1d, output_1d)
        return results.view(orig_shape)

    def indexed_out(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        row_indices: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        logits_2d, token_ids_1d, orig_shape = self._prepare_inputs(logits, token_ids)
        row_indices_1d = self._prepare_indices(row_indices, logits)
        output_1d = self._prepare_output(output, orig_shape)
        results = self._backend.fused_logp_forward_indexed_out(
            logits_2d, token_ids_1d, row_indices_1d, output_1d
        )
        return results.view(orig_shape)

    def indexed_fp32(
        self, logits: torch.Tensor, token_ids: torch.Tensor, row_indices: torch.Tensor
    ) -> torch.Tensor:
        logits_2d, token_ids_1d, orig_shape = self._prepare_inputs(logits, token_ids)
        row_indices_1d = self._prepare_indices(row_indices, logits)
        results = self._backend.fused_logp_forward_indexed_fp32(
            logits_2d, token_ids_1d, row_indices_1d
        )
        return results.view(orig_shape)

    @staticmethod
    def _online_inputs(
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        row_indices: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        check_online_logp_inputs(logits, token_ids, row_indices, output)

        def flatten_ids(ids: torch.Tensor) -> torch.Tensor:
            # Convert directly to contiguous int64 before flattening. Reshaping
            # first can keep a second temporary alive during the conversion.
            converted = ids.to(
                device=logits.device, dtype=torch.long, memory_format=torch.contiguous_format
            )
            return converted.contiguous().view(-1)

        return (
            logits.reshape(-1, logits.size(-1)),
            flatten_ids(token_ids),
            None if row_indices is None else flatten_ids(row_indices),
        )

    def online_out(
        self, logits: torch.Tensor, token_ids: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        logits_2d, token_ids_1d, _ = self._online_inputs(logits, token_ids, output=output)
        output_1d = output.view(-1)
        results = self._backend.fused_logp_forward_online_out(logits_2d, token_ids_1d, output_1d)
        return results.view(logits.shape[:-1])

    def online_fp32(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        logits_2d, token_ids_1d, _ = self._online_inputs(logits, token_ids)
        results = self._backend.fused_logp_forward_online_fp32(logits_2d, token_ids_1d)
        return results.view(logits.shape[:-1])

    def online_indexed_out(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        row_indices: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        logits_2d, token_ids_1d, row_indices_1d = self._online_inputs(
            logits, token_ids, row_indices, output
        )
        output_1d = output.view(-1)
        results = self._backend.fused_logp_forward_online_indexed_out(
            logits_2d, token_ids_1d, row_indices_1d, output_1d
        )
        return results.view(logits.shape[:-1])

    def online_indexed_fp32(
        self, logits: torch.Tensor, token_ids: torch.Tensor, row_indices: torch.Tensor
    ) -> torch.Tensor:
        logits_2d, token_ids_1d, row_indices_1d = self._online_inputs(
            logits, token_ids, row_indices
        )
        results = self._backend.fused_logp_forward_online_indexed_fp32(
            logits_2d, token_ids_1d, row_indices_1d
        )
        return results.view(logits.shape[:-1])


class DeterministicLogpCUDAOp(FusedLogpGenericOp):
    """Batch-invariant deterministic CUDA LogP.

    The default call path returns float32 output so tests and downstream KL
    code observe the fixed reduction result before any lower-precision cast.
    Dense, indexed and out calls support recursively differentiable CUDA gradients.
    Explicit FP64 methods use double-precision arithmetic throughout.
    """

    is_batch_invariant = True

    def __init__(self):
        if not _EXT_AVAILABLE or not hasattr(_C, "deterministic_logp_forward_fp32"):
            raise RuntimeError("Deterministic CUDA logp kernel is unavailable.")
        self._backend = _C
        self.op = self._backend.deterministic_logp_forward_fp32
        logger.info("Successfully linked to precompiled _C.deterministic_logp kernel.")

    def _prepare_inputs(self, logits, token_ids):
        """Return ``(rows, vocab)`` logits, flat contiguous int64 ``token_ids`` and the row shape.

        ``token_ids`` is moved to the ``logits`` device; the row shape is ``logits.shape[:-1]``.
        """
        shape = logits.shape[:-1]
        rows = logits.numel() // logits.shape[-1]
        return (
            logits.reshape(rows, logits.shape[-1]),
            token_ids.reshape(token_ids.numel())
            .to(device=logits.device, dtype=torch.long)
            .contiguous(),
            shape,
        )

    def _prepare_output(self, output, shape):
        """Return ``output`` flattened to 1-D; raise ``ValueError`` if its shape isn't ``shape``."""
        if output.shape != shape:
            raise ValueError(
                f"output shape {tuple(output.shape)} must match logits leading shape {tuple(shape)}"
            )
        return output.reshape(output.numel())

    def _prepare_indices(self, row_indices, logits):
        """Return ``row_indices`` as a flat contiguous int64 vector on the ``logits`` device."""
        return (
            row_indices.reshape(row_indices.numel())
            .to(device=logits.device, dtype=torch.long)
            .contiguous()
        )

    def __call__(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        return self.apply_fp32(logits, token_ids)

    def apply(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        return self.apply_fp32(logits, token_ids)

    def apply_fp32(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Return float32 ``log_softmax(logits)`` at ``token_ids``, shaped ``logits.shape[:-1]``.

        Rows with an out-of-range token id are 0. When ``logits`` needs reverse/forward AD or a
        functorch transform, the recursively differentiable ``_Logp`` node computes the result
        (and raises ``TypeError`` for float64 logits); otherwise the FP32 forward kernel runs.
        """
        if _needs_ad(logits):
            return _deterministic_logp(logits, token_ids, None, self._backend, False)
        logits_2d, token_ids_1d, orig_shape = self._prepare_inputs(logits, token_ids)
        results = self._backend.deterministic_logp_forward_fp32(logits_2d, token_ids_1d)
        return results.view(orig_shape)

    def _validate_out(self, logits, token_ids, row_indices, output, fp64=False):
        """Raise unless ``output`` can safely receive the LogP result; return nothing.

        A shape mismatch raises ``ValueError``; every other violation raises ``RuntimeError``.
        ``output`` must match the logits row shape, be contiguous on the logits device and be
        float16/bfloat16/float32/float64 (float64 when ``fp64``). It must not share storage with any
        input, and under grad mode or AD it must also not require grad.
        """
        self._prepare_output(output, logits.shape[:-1])
        if output.device != logits.device or not output.is_contiguous():
            raise RuntimeError("output must be contiguous and on the logits device")
        allowed = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        if output.dtype not in allowed or (fp64 and output.dtype != torch.float64):
            raise RuntimeError("output dtype must be floating point (float64 for FP64 interfaces)")
        if (torch.is_grad_enabled() or _needs_ad(logits)) and output.requires_grad:
            raise RuntimeError(
                "out buffer must not require gradients; detach it after the previous backward"
            )
        # The native kernel writes rows while other blocks still read the inputs, so an
        # aliasing buffer corrupts results even without autograd.
        for tensor in (logits, token_ids, row_indices):
            if tensor is not None and torch._C._overlaps(
                _storage_tensor(output), _storage_tensor(tensor)
            ):
                raise RuntimeError("out buffer must not share storage with inputs")

    def _copy_out(self, logits, token_ids, row_indices, output, fp64=False):
        """Copy the differentiable FP32 or FP64 LogP into ``output`` and return ``output``.

        In indexed mode, rows not named by an in-range ``row_indices`` entry keep their current
        ``output`` values.
        """
        # copy_ supplies the standard autograd mutation/version tracking. In
        # indexed mode unselected buffer values are constants, not zero-filled.
        if row_indices is None:
            result = (
                self.apply_fp64(logits, token_ids) if fp64 else self.apply_fp32(logits, token_ids)
            )
        else:
            result = (
                self.indexed_fp64(logits, token_ids, row_indices)
                if fp64
                else self.indexed_fp32(logits, token_ids, row_indices)
            )
            rows = self._prepare_indices(row_indices, logits)
            mask = _selection(rows, result.numel(), self._backend)
            result = torch.where(mask.reshape(result.shape), result, output)
        output.copy_(result)
        return output

    def out(
        self, logits: torch.Tensor, token_ids: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        """Write each row's FP32-computed LogP into ``output`` (cast to its dtype) and return it.

        Under AD the ``_Logp`` result is copied in with ``copy_`` so gradients flow and ``output``
        is returned; otherwise the forward kernel writes ``output`` in place and a view of it is
        returned.
        """
        self._validate_out(logits, token_ids, None, output)
        if _needs_ad(logits):
            return self._copy_out(logits, token_ids, None, output)
        logits_2d, token_ids_1d, orig_shape = self._prepare_inputs(logits, token_ids)
        results = self._backend.deterministic_logp_forward_out(
            logits_2d, token_ids_1d, self._prepare_output(output, orig_shape)
        )
        return results.view(orig_shape)

    def indexed_out(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        row_indices: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Write LogP for the rows in ``row_indices`` into ``output``; other rows keep their values.

        Out-of-range row indices are skipped. Under AD the FP32 ``_Logp`` result is merged and
        copied in with ``copy_`` so gradients flow; otherwise the indexed forward kernel writes
        ``output`` in place (it requires 16-byte aligned logits) and a view of it is returned.
        """
        self._validate_out(logits, token_ids, row_indices, output)
        if _needs_ad(logits):
            return self._copy_out(logits, token_ids, row_indices, output)
        logits_2d, token_ids_1d, orig_shape = self._prepare_inputs(logits, token_ids)
        results = self._backend.deterministic_logp_forward_indexed_out(
            logits_2d,
            token_ids_1d,
            self._prepare_indices(row_indices, logits),
            self._prepare_output(output, orig_shape),
        )
        return results.view(orig_shape)

    def apply_fp64(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Return float64 LogP per row of float64 ``logits``, shaped ``logits.shape[:-1]``.

        Computed with FP64 arithmetic; out-of-range token ids give 0. Other dtypes raise
        ``TypeError``.
        """
        return self._fp64(logits, token_ids, None)

    def indexed_fp64(
        self, logits: torch.Tensor, token_ids: torch.Tensor, row_indices: torch.Tensor
    ) -> torch.Tensor:
        """Return float64 LogP for the rows in ``row_indices``; all other rows are zero."""
        return self._fp64(logits, token_ids, self._prepare_indices(row_indices, logits))

    def _fp64(self, logits, token_ids, row_indices):
        """Compute float64 LogP, restricted to the prepared ``row_indices`` when given.

        Raises ``TypeError`` for non-float64 logits and ``RuntimeError`` if the FP64 kernel is not
        built. Uses the differentiable ``_Logp`` node when AD is needed, else the FP64 kernel.
        """
        if logits.dtype != torch.float64:
            raise TypeError("FP64 LogP requires float64 logits")
        _require_deterministic_symbols(self._backend, "deterministic_logp_forward_fp64")
        if _needs_ad(logits):
            return _deterministic_logp(logits, token_ids, row_indices, self._backend, True)
        x, labels, shape = self._prepare_inputs(logits, token_ids)
        result, _ = self._backend.deterministic_logp_forward_fp64(x, labels, row_indices, False)
        return result.reshape(shape)

    def out_fp64(
        self, logits: torch.Tensor, token_ids: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        """Copy the FP64 LogP into float64 ``output`` with a differentiable ``copy_``; return it."""
        self._validate_out(logits, token_ids, None, output, fp64=True)
        return self._copy_out(logits, token_ids, None, output, fp64=True)

    def indexed_out_fp64(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        row_indices: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Copy FP64 LogP for the rows in ``row_indices`` into float64 ``output``; return it.

        Rows not named by an in-range index keep their current ``output`` values.
        """
        self._validate_out(logits, token_ids, row_indices, output, fp64=True)
        return self._copy_out(logits, token_ids, row_indices, output, fp64=True)

    online_fp64 = apply_fp64
    online_indexed_fp64 = indexed_fp64
    online_out_fp64 = out_fp64
    online_indexed_out_fp64 = indexed_out_fp64

    def indexed_fp32(
        self, logits: torch.Tensor, token_ids: torch.Tensor, row_indices: torch.Tensor
    ) -> torch.Tensor:
        """Return float32 LogP for the rows in ``row_indices``; all other rows are zero.

        Uses the recursively differentiable ``_Logp`` node when AD is needed, else the kernel.
        """
        logits_2d, token_ids_1d, orig_shape = self._prepare_inputs(logits, token_ids)
        row_indices_1d = self._prepare_indices(row_indices, logits)
        if _needs_ad(logits):
            return _deterministic_logp(logits, token_ids, row_indices_1d, self._backend, False)
        results = self._backend.deterministic_logp_forward_indexed_fp32(
            logits_2d, token_ids_1d, row_indices_1d
        )
        return results.view(orig_shape)

    def online_out(
        self, logits: torch.Tensor, token_ids: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        return self.out(logits, token_ids, output)

    def online_fp32(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        return self.apply_fp32(logits, token_ids)

    def online_indexed_out(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        row_indices: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        return self.indexed_out(logits, token_ids, row_indices, output)

    def online_indexed_fp32(
        self, logits: torch.Tensor, token_ids: torch.Tensor, row_indices: torch.Tensor
    ) -> torch.Tensor:
        return self.indexed_fp32(logits, token_ids, row_indices)
