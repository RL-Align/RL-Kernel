# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GLM-5.4 embedding, RMSNorm, residual-add and layer-shell boundary (RFC #1388 row 12).

Frozen contract (``docs/architecture/glm54-embedding-norm-residual-design.md``):

* ``hidden_size = 6144``, ``vocab_size = 154880``, ``rms_norm_eps = 1e-5``.
* Embedding is an exact BF16/FP32 row gather; LM-head padding rows
  ``[154880, 155648)`` are not valid embedding ids.
* RMSNorm computes ``BF16((FP32(x) * rsqrt(mean(x^2) + 1e-5)) * FP32(weight))``
  with one final BF16 rounding and the multiplication order ``(x * r) * w``.
  This ``1e-5`` is GLM-5.4-specific and is not the DSv4 ``rmsnorm_residual``
  ``1e-6`` or the row-22 damp-gate ``finfo(dtype).eps``.
* Residual add computes ``BF16(FP32(hidden) + FP32(delta))`` with one rounding.
* The layer shell keeps every public tensor BF16; attention/MLP callbacks must
  return BF16, contiguous tensors or the shell fails closed.

This module only composes existing deterministic operators. It does not change
shared kernel/contract semantics. The GLM constants are local until row 04
(config/fixture) lands and becomes the single source of truth. CUDA paths fail
closed when the ``_C`` extension or SM90 symbols are missing; they never fall
back to a CPU implementation. CPU paths are the explicit native/gold path used
by CPU tests. ROCm qualification is out of scope for row 12.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.canonical_backward import active_session
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32
from rl_engine.ops.embedding.canonical_embedding import canonical_embedding
from rl_engine.ops.norm.canonical_rmsnorm import canonical_cuda_rmsnorm
from rl_engine.reference.embedding.embedding import NativeEmbeddingOp
from rl_engine.reference.norm.rms_norm import NativeRMSNormOp, shape_invariant_rstd

GLM54_HIDDEN_SIZE = 6144
GLM54_VOCAB_SIZE = 154880
GLM54_RMS_NORM_EPS = 1e-5
GLM54_LORA_RANK = 16
GLM54_LORA_ALPHA = 32

_EMBEDDING_DTYPES = (torch.bfloat16, torch.float32)
_RMS_NORM_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)
_SIGNED_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)


@dataclass(frozen=True)
class Glm54NormResidualSpec:
    """GLM-5.4 dimensions/epsilon with an explicit reduced-size test surface."""

    hidden_size: int = GLM54_HIDDEN_SIZE
    vocab_size: int = GLM54_VOCAB_SIZE
    rms_norm_eps: float = GLM54_RMS_NORM_EPS

    def __post_init__(self) -> None:
        if isinstance(self.hidden_size, bool) or not isinstance(self.hidden_size, int):
            raise TypeError("hidden_size must be an integer")
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if isinstance(self.vocab_size, bool) or not isinstance(self.vocab_size, int):
            raise TypeError("vocab_size must be an integer")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        eps = self.rms_norm_eps
        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise TypeError("rms_norm_eps must be a finite positive float")
        if not math.isfinite(float(eps)) or float(eps) <= 0.0:
            raise ValueError("rms_norm_eps must be a finite positive float")


GLM54_SPEC = Glm54NormResidualSpec()


def _validate_spec(spec: Any) -> Glm54NormResidualSpec:
    if not isinstance(spec, Glm54NormResidualSpec):
        raise TypeError(f"spec must be Glm54NormResidualSpec, got {type(spec).__name__}")
    return spec


def _validate_eps(eps: Any, spec: Glm54NormResidualSpec) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError(f"eps must be a finite float, got {type(eps).__name__}")
    eps_f = float(eps)
    if not math.isfinite(eps_f):
        raise ValueError(f"eps must be finite, got {eps!r}")
    expected = float(spec.rms_norm_eps)
    if eps_f != expected:
        raise ValueError(f"GLM-5.4 RMSNorm requires eps={expected!r}, got {eps_f!r}")
    return eps_f


def _reject_rocm(device: torch.device) -> None:
    if torch.version.hip is not None and device.type == "cuda":
        raise RuntimeError(
            "GLM-5.4 row 12 is CUDA/SM90 qualified only; ROCm is not validated "
            "(tracked for row 50 / follow-up)"
        )


def _require_rms_norm_cuda_extension() -> None:
    if not (
        _EXT_AVAILABLE
        and _C is not None
        and hasattr(_C, "rmsnorm_forward")
        and hasattr(_C, "rmsnorm_backward_dx")
    ):
        raise RuntimeError(
            "CUDA RMSNorm extension (_C.rmsnorm_forward/_C.rmsnorm_backward_dx) is "
            "unavailable; refusing silent native/CPU fallback"
        )


def _validate_embedding_weight(weight: torch.Tensor, spec: Glm54NormResidualSpec) -> None:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"embedding weight must be a Tensor, got {type(weight).__name__}")
    if weight.ndim != 2:
        raise ValueError(f"embedding weight must be 2D [vocab, hidden], got {tuple(weight.shape)}")
    expected_shape = (spec.vocab_size, spec.hidden_size)
    if tuple(weight.shape) != expected_shape:
        raise ValueError(
            f"embedding weight shape {tuple(weight.shape)} != expected {expected_shape}"
        )
    if weight.dtype not in _EMBEDDING_DTYPES:
        raise TypeError(f"embedding weight dtype must be bfloat16 or float32, got {weight.dtype}")
    if not weight.is_contiguous():
        raise ValueError("embedding weight must be contiguous")


def _validate_token_ids(
    token_ids: torch.Tensor, weight: torch.Tensor, spec: Glm54NormResidualSpec
) -> None:
    if not isinstance(token_ids, torch.Tensor):
        raise TypeError(f"token_ids must be a Tensor, got {type(token_ids).__name__}")
    if token_ids.is_floating_point() or token_ids.is_complex() or token_ids.dtype == torch.bool:
        raise TypeError(f"token_ids must use an integer dtype, got {token_ids.dtype}")
    if token_ids.device != weight.device:
        raise ValueError(f"token_ids device {token_ids.device} != weight device {weight.device}")
    # Widen before comparing: PyTorch wraps the Python scalar threshold to the
    # tensor dtype, so narrow int8/uint8/int16 ids would otherwise reject legal
    # values (e.g. 154880 wraps to 0 in int8/uint8 and to 23808 in int16).
    flat = token_ids.reshape(-1).to(torch.int64)
    if flat.numel() == 0:
        return
    invalid = (flat < 0) | (flat >= spec.vocab_size)
    if bool(invalid.any().item()):
        min_id = int(flat.min().item())
        max_id = int(flat.max().item())
        raise ValueError(f"token_ids must be in [0, {spec.vocab_size}), got [{min_id}, {max_id}]")


def _default_embedding_op(device: torch.device) -> Any:
    if device.type == "cuda":
        _reject_rocm(device)
        from rl_engine.backends.cuda.embedding.embedding import SM90EmbeddingOp

        return SM90EmbeddingOp()
    if device.type == "cpu":
        return NativeEmbeddingOp()
    raise RuntimeError(f"glm54_embedding supports CPU gold and CUDA SM90 only, got device {device}")


def _call_embedding_op(op: Any, token_ids: torch.Tensor, weight: torch.Tensor) -> Any:
    forward = getattr(op, "forward", None)
    if callable(forward):
        return forward(token_ids, weight)
    if callable(op):
        return op(token_ids, weight)
    raise TypeError("embedding op must be callable or provide forward()")


def _validate_embedding_output(
    output: Any,
    token_ids: torch.Tensor,
    weight: torch.Tensor,
    spec: Glm54NormResidualSpec,
) -> torch.Tensor:
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"embedding op must return a Tensor, got {type(output).__name__}")
    expected_shape = (*token_ids.shape, spec.hidden_size)
    if tuple(output.shape) != expected_shape:
        raise ValueError(
            f"embedding output shape {tuple(output.shape)} != expected {expected_shape}"
        )
    if output.dtype != weight.dtype:
        raise TypeError(f"embedding output dtype {output.dtype} != weight dtype {weight.dtype}")
    if output.device != weight.device:
        raise ValueError(
            f"embedding output device {output.device} != weight device {weight.device}"
        )
    return output


def _normalize_expected_device(device: torch.device | str, actual: torch.device) -> torch.device:
    expected = torch.device(device)
    # Unindexed ``cuda`` (e.g. the string ``"cuda"``) does not compare equal to
    # the concrete index on a CUDA tensor; only normalize when actual is CUDA so
    # non-CUDA mismatches keep the same error behavior.
    if expected.type == "cuda" and expected.index is None and actual.type == "cuda":
        expected = torch.device("cuda", actual.index)
    return expected


def validate_logical_keys(
    logical_keys: torch.Tensor,
    *,
    expected_rows: int,
    device: torch.device | str | None = None,
    require_active: bool = True,
) -> torch.Tensor:
    """Validate one use's logical-row keys for canonical parameter reductions.

    A row is either active (all columns non-negative) or padding (all columns
    ``-1``). Active keys must be unique within this call; cross-use uniqueness
    is the caller's partition contract because the canonical session merges
    uses by logical key order without deduplicating them.
    """

    if not isinstance(logical_keys, torch.Tensor):
        raise TypeError(f"logical_keys must be a Tensor, got {type(logical_keys).__name__}")
    if isinstance(expected_rows, bool) or not isinstance(expected_rows, int):
        raise TypeError("expected_rows must be an integer")
    if expected_rows < 0:
        raise ValueError("expected_rows must be non-negative")
    if logical_keys.ndim != 2:
        raise ValueError(
            f"logical keys must be 2D [rows, 2|3], got shape {tuple(logical_keys.shape)}"
        )
    width = int(logical_keys.shape[-1])
    if width not in (2, 3):
        raise ValueError(f"logical key width must be 2 or 3, got {width}")
    if logical_keys.dtype not in _SIGNED_INTEGER_DTYPES:
        raise TypeError(f"logical keys must use a signed integer dtype, got {logical_keys.dtype}")
    if int(logical_keys.shape[0]) != expected_rows:
        raise ValueError(
            f"logical key rows {int(logical_keys.shape[0])} != expected rows {expected_rows}"
        )
    if device is not None and logical_keys.device != _normalize_expected_device(
        device, logical_keys.device
    ):
        raise ValueError(f"logical keys device {logical_keys.device} != expected device {device}")

    # Keep every check on fixed-shape device tensors and synchronize once on
    # the valid path. Data-dependent boolean indexing and ``torch.unique`` both
    # force extra CUDA device-to-host syncs, which serialize the training loop.
    keys = logical_keys.to(torch.int64)
    rows = int(keys.shape[0])
    inactive = keys[:, 0] < 0
    inactive_bad = (inactive.unsqueeze(1) & (keys != -1)).any()
    active_negative_bad = ((~inactive).unsqueeze(1) & (keys < 0)).any()
    no_active_bad = ((~inactive).sum() == 0) if require_active else None
    if rows > 1:
        # Lexicographic stable sort of fixed-shape keys; adjacent equal active
        # rows are duplicates (padding rows are all -1 and excluded).
        order = torch.arange(rows, device=keys.device)
        for column in range(width - 1, -1, -1):
            values = keys.index_select(0, order)[:, column]
            order = order.index_select(0, torch.argsort(values, stable=True))
        ordered = keys.index_select(0, order)
        adjacent_equal = (ordered[1:] == ordered[:-1]).all(dim=1)
        duplicate_bad = (adjacent_equal & (ordered[1:, 0] >= 0)).any()
    else:
        duplicate_bad = inactive_bad.new_zeros(())
    checks = [inactive_bad, active_negative_bad, duplicate_bad]
    if no_active_bad is not None:
        checks.append(no_active_bad)
    if bool(torch.stack(checks).any()):
        # Error path only: distinguish the original messages in priority order.
        if bool(inactive_bad):
            raise ValueError("inactive logical key rows must have every column set to -1")
        if bool(active_negative_bad):
            raise ValueError("active logical key rows must not contain negative columns")
        if no_active_bad is not None and bool(no_active_bad):
            raise ValueError("logical keys contain no active rows")
        raise ValueError("duplicate active logical keys within a single use")
    return logical_keys


def _validate_embedding_keys(token_ids: torch.Tensor, logical_keys: torch.Tensor) -> torch.Tensor:
    if not isinstance(logical_keys, torch.Tensor):
        raise TypeError(f"logical_keys must be a Tensor, got {type(logical_keys).__name__}")
    if logical_keys.ndim < 2:
        raise ValueError(
            f"logical keys must have shape token_ids.shape + (2|3), got {tuple(logical_keys.shape)}"
        )
    width = int(logical_keys.shape[-1])
    if width not in (2, 3):
        raise ValueError(f"logical key width must be 2 or 3, got {width}")
    leading = tuple(logical_keys.shape[:-1])
    numel = token_ids.numel()
    if leading != tuple(token_ids.shape) and not (
        logical_keys.ndim == 2 and int(logical_keys.shape[0]) == numel
    ):
        raise ValueError(
            f"logical key leading shape {leading} must match token_ids shape "
            f"{tuple(token_ids.shape)} or be [numel, width]"
        )
    keys_2d = logical_keys.reshape(-1, width)
    validate_logical_keys(
        keys_2d,
        expected_rows=numel,
        device=token_ids.device,
        require_active=numel > 0,
    )
    return keys_2d


def glm54_embedding(
    token_ids: torch.Tensor,
    weight: torch.Tensor,
    *,
    spec: Glm54NormResidualSpec = GLM54_SPEC,
    op: Any | None = None,
) -> torch.Tensor:
    """GLM-5.4 embedding lookup (exact row gather, no arithmetic)."""

    _validate_spec(spec)
    _validate_embedding_weight(weight, spec)
    _validate_token_ids(token_ids, weight, spec)
    chosen = op if op is not None else _default_embedding_op(weight.device)
    output = _call_embedding_op(chosen, token_ids, weight)
    return _validate_embedding_output(output, token_ids, weight, spec)


def glm54_canonical_embedding(
    token_ids: torch.Tensor,
    weight: torch.Tensor,
    logical_keys: torch.Tensor,
    *,
    spec: Glm54NormResidualSpec = GLM54_SPEC,
    forward_op: Any | None = None,
    family: str = "cuda",
    parameter_id: str = "embed_tokens.weight",
) -> torch.Tensor:
    """Canonical logical-key embedding forward/VJP wrapper for GLM-5.4.

    Requires an active ``canonical_backward_session``. Under ``torch.no_grad()``
    or ``torch.inference_mode()`` the wrapper falls back to ``glm54_embedding``
    and registers no session use, so grad-disabled calls do not count toward
    ``expect_uses`` and cannot leave a dangling canonical submission. Empty
    token batches take the same row-wise path because they have no logical rows
    to reduce.
    """

    _validate_spec(spec)
    _validate_embedding_weight(weight, spec)
    _validate_token_ids(token_ids, weight, spec)
    keys_2d = _validate_embedding_keys(token_ids, logical_keys)
    if not isinstance(parameter_id, str) or not parameter_id:
        raise ValueError("parameter_id must be a non-empty string")
    if not isinstance(family, str):
        raise TypeError("family must be a string")
    if active_session() is None:
        raise RuntimeError("canonical embedding requires an active backward session")
    if forward_op is None:
        default_op = _default_embedding_op(token_ids.device)

        def _default_forward_op(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            return _call_embedding_op(default_op, ids, table)

        forward_op = _default_forward_op
    elif not callable(forward_op):
        raise TypeError("forward_op must be callable")
    if token_ids.numel() == 0 or not torch.is_grad_enabled():
        # ``autograd.Function.apply`` still runs forward under no_grad /
        # inference_mode but never calls backward to submit the registered use,
        # and empty batches have no logical rows to reduce; skip canonical
        # registration and use the row-wise embedding path.
        return glm54_embedding(token_ids, weight, spec=spec, op=forward_op)
    output = canonical_embedding(
        token_ids,
        weight,
        keys_2d,
        forward_op=forward_op,
        family=family,
        parameter_id=parameter_id,
    )
    return _validate_embedding_output(output, token_ids, weight, spec)


def _validate_rms_norm_x(
    x: torch.Tensor,
    weight: torch.Tensor,
    spec: Glm54NormResidualSpec,
) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a Tensor, got {type(x).__name__}")
    if x.ndim < 1:
        raise ValueError("x must have at least one dimension [..., hidden]")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"glm54_rms_norm requires BF16 x, got {x.dtype}")
    if int(x.shape[-1]) != spec.hidden_size:
        raise ValueError(f"x last dimension {int(x.shape[-1])} != hidden_size {spec.hidden_size}")
    if x.numel() == 0:
        raise ValueError("glm54_rms_norm requires T > 0 tokens; empty input is rejected")
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"weight must be a Tensor, got {type(weight).__name__}")
    if weight.ndim != 1 or int(weight.shape[0]) != spec.hidden_size:
        raise ValueError(f"weight must have shape ({spec.hidden_size},), got {tuple(weight.shape)}")
    if weight.dtype not in _RMS_NORM_WEIGHT_DTYPES:
        raise TypeError(f"RMSNorm weight dtype must be bfloat16 or float32, got {weight.dtype}")
    if weight.device != x.device:
        raise ValueError(f"weight device {weight.device} != x device {x.device}")


def _default_rms_norm_op(x: torch.Tensor) -> Any:
    if x.is_cuda:
        _reject_rocm(x.device)
        _require_rms_norm_cuda_extension()
        from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCudaOp

        return RMSNormCudaOp()
    if x.device.type == "cpu":
        return NativeRMSNormOp()
    raise RuntimeError(f"glm54_rms_norm supports CPU gold and CUDA only, got device {x.device}")


def _call_rms_norm_op(op: Any, x_2d: torch.Tensor, weight: torch.Tensor, eps: float) -> Any:
    forward = getattr(op, "forward", None)
    if callable(forward):
        return forward(x_2d, weight, eps=eps)
    if callable(op):
        return op(x_2d, weight, eps=eps)
    raise TypeError("RMSNorm op must be callable or provide forward()")


def _validate_rms_norm_output(output: Any, x_2d: torch.Tensor, *, name: str) -> torch.Tensor:
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"{name} must return a Tensor, got {type(output).__name__}")
    if tuple(output.shape) != tuple(x_2d.shape):
        raise ValueError(
            f"{name} output shape {tuple(output.shape)} != expected {tuple(x_2d.shape)}"
        )
    if output.dtype != x_2d.dtype:
        raise TypeError(f"{name} output dtype {output.dtype} != x dtype {x_2d.dtype}")
    if output.device != x_2d.device:
        raise ValueError(f"{name} output device {output.device} != x device {x_2d.device}")
    return output


def glm54_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float | None = None,
    spec: Glm54NormResidualSpec = GLM54_SPEC,
    op: Any | None = None,
) -> torch.Tensor:
    """GLM-5.4 RMSNorm over any leading shape ``[..., H]`` with eps ``1e-5``."""

    _validate_spec(spec)
    eps_f = _validate_eps(spec.rms_norm_eps if eps is None else eps, spec)
    _validate_rms_norm_x(x, weight, spec)
    hidden = int(x.shape[-1])
    x_2d = x.contiguous().view(-1, hidden)
    weight_c = weight.contiguous()
    chosen = op if op is not None else _default_rms_norm_op(x)
    output = _call_rms_norm_op(chosen, x_2d, weight_c, eps_f)
    output = _validate_rms_norm_output(output, x_2d, name="glm54_rms_norm")
    return output.reshape(x.shape)


class _Glm54CpuCanonicalRMSNorm(torch.autograd.Function):
    """CPU native-gold counterpart of ``canonical_cuda_rmsnorm``.

    The shared canonical RMSNorm modules require CUDA/Triton kernels. This CPU
    path uses ``NativeRMSNormOp`` arithmetic plus the same canonical backward
    session row-submission/sorting contract so CPU layout tests are possible.
    CUDA tensors never dispatch here: they require the compiled extension or
    fail closed before reaching this class.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        logical_keys: torch.Tensor,
        parameter_id: str,
    ) -> torch.Tensor:
        session = active_session()
        if session is None:
            raise RuntimeError("canonical RMSNorm requires an active backward session")
        x_c = x.contiguous()
        weight_c = weight.contiguous()
        x_f = x_c.float()
        rstd = shape_invariant_rstd(x_f, float(eps))
        y = ((x_f * rstd.unsqueeze(-1)) * weight_c.float()).to(x_c.dtype)
        ctx.save_for_backward(x_c, weight_c, rstd)
        ctx.session = session
        ctx.parameter_id = str(parameter_id)
        ctx.slot = session.register(ctx.parameter_id, logical_keys)
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        x, weight, rstd = ctx.saved_tensors
        dy = grad_out.contiguous()
        x_f = x.float()
        dy_f = dy.float()
        weight_f = weight.float()
        hidden = int(x.shape[-1])
        gw = dy_f * weight_f
        prod = gw * x_f
        if hidden % 32 == 0:
            dot = prod.reshape(*prod.shape[:-1], -1, 32).sum(dim=-1).sum(dim=-1, keepdim=True)
        else:
            dot = prod.sum(dim=-1, keepdim=True)
        r = rstd.float().unsqueeze(-1)
        dx_f = r * gw - x_f * (r * r * r) * dot / float(hidden)
        dx = dx_f.to(x.dtype)
        dw = None
        if ctx.needs_input_grad[1]:
            rows = dy_f * x_f * rstd.float().unsqueeze(-1)
            dw = ctx.session.submit_rows(
                ctx.parameter_id,
                ctx.slot,
                rows,
                lambda ordered: reduce_rows_fp32(ordered).to(weight.dtype),
            )
        record_backward(
            "rms_norm",
            kernel_id=(
                "rl_engine.reference.norm.rms_norm.NativeRMSNormOp"
                "+rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32"
            ),
            impl="cpu_native_canonical_rowfold",
            family="pytorch",
        )
        return dx, dw, None, None, None


def _validate_canonical_rms_norm_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    spec: Glm54NormResidualSpec,
) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a Tensor, got {type(x).__name__}")
    if x.ndim != 2:
        raise ValueError(f"glm54_canonical_rms_norm requires 2D x [T, H], got {tuple(x.shape)}")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"glm54_canonical_rms_norm requires BF16 x, got {x.dtype}")
    if int(x.shape[-1]) != spec.hidden_size:
        raise ValueError(f"x last dimension {int(x.shape[-1])} != hidden_size {spec.hidden_size}")
    if int(x.shape[0]) == 0:
        raise ValueError("glm54_canonical_rms_norm requires T > 0 tokens")
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"weight must be a Tensor, got {type(weight).__name__}")
    if weight.ndim != 1 or int(weight.shape[0]) != spec.hidden_size:
        raise ValueError(f"weight must have shape ({spec.hidden_size},), got {tuple(weight.shape)}")
    if weight.dtype not in _RMS_NORM_WEIGHT_DTYPES:
        raise TypeError(f"RMSNorm weight dtype must be bfloat16 or float32, got {weight.dtype}")
    if weight.device != x.device:
        raise ValueError(f"weight device {weight.device} != x device {x.device}")


def _glm54_canonical_rms_norm_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    keys_2d: torch.Tensor,
    *,
    eps_f: float,
    spec: Glm54NormResidualSpec,
    parameter_id: str,
) -> torch.Tensor:
    """Canonical RMSNorm body for inputs and validated, contiguous ``keys_2d``."""

    if active_session() is None:
        raise RuntimeError("canonical RMSNorm requires an active backward session")
    x_c = x.contiguous()
    weight_c = weight.contiguous()
    if not weight.requires_grad or not torch.is_grad_enabled():
        # A frozen norm weight has no canonical parameter VJP to fold, and under
        # ``torch.no_grad()`` / ``torch.inference_mode()`` the autograd.Function
        # still runs forward but never calls backward to submit the registered
        # use. Registering a session use in either case would strand it and make
        # ``validate_complete`` fail (e.g. frozen GLM LoRA / shell with logical
        # keys or grad-disabled eval sharing a session), so use the row-wise
        # operator path for forward and per-token dx. Grad-disabled calls do not
        # count toward ``expect_uses``.
        output = glm54_rms_norm(x_c, weight_c, eps=eps_f, spec=spec)
        return _validate_rms_norm_output(output, x_c, name="glm54_canonical_rms_norm")
    if x.is_cuda:
        _reject_rocm(x.device)
        _require_rms_norm_cuda_extension()
        output = canonical_cuda_rmsnorm(
            x_c,
            weight_c,
            eps=eps_f,
            logical_keys=keys_2d,
            parameter_id=parameter_id,
        )
    elif x.device.type == "cpu":
        output = _Glm54CpuCanonicalRMSNorm.apply(x_c, weight_c, eps_f, keys_2d, parameter_id)
    else:
        raise RuntimeError(
            f"glm54_canonical_rms_norm supports CPU gold and CUDA only, got device {x.device}"
        )
    return _validate_rms_norm_output(output, x_c, name="glm54_canonical_rms_norm")


def glm54_canonical_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    logical_keys: torch.Tensor,
    *,
    eps: float | None = None,
    spec: Glm54NormResidualSpec = GLM54_SPEC,
    parameter_id: str,
) -> torch.Tensor:
    """Canonical logical-key RMSNorm wrapper for GLM-5.4 (2D ``x``).

    Under ``torch.no_grad()`` or ``torch.inference_mode()`` the wrapper takes
    the row-wise path and registers no canonical session use.
    """

    _validate_spec(spec)
    eps_f = _validate_eps(spec.rms_norm_eps if eps is None else eps, spec)
    _validate_canonical_rms_norm_inputs(x, weight, spec)
    if not isinstance(logical_keys, torch.Tensor):
        raise TypeError(f"logical_keys must be a Tensor, got {type(logical_keys).__name__}")
    if not isinstance(parameter_id, str) or not parameter_id:
        raise ValueError("parameter_id must be a non-empty string")
    keys_2d = validate_logical_keys(
        logical_keys,
        expected_rows=int(x.shape[0]),
        device=x.device,
        require_active=True,
    ).contiguous()
    return _glm54_canonical_rms_norm_impl(
        x,
        weight,
        keys_2d,
        eps_f=eps_f,
        spec=spec,
        parameter_id=parameter_id,
    )


def glm54_residual_add(
    hidden: torch.Tensor,
    delta: torch.Tensor,
    *,
    spec: Glm54NormResidualSpec = GLM54_SPEC,
) -> torch.Tensor:
    """GLM-5.4 residual add: ``BF16(FP32(hidden) + FP32(delta))``, one rounding."""

    _validate_spec(spec)
    if not isinstance(hidden, torch.Tensor) or not isinstance(delta, torch.Tensor):
        raise TypeError("hidden and delta must both be Tensors")
    if hidden.dtype != torch.bfloat16 or delta.dtype != torch.bfloat16:
        raise TypeError(
            f"glm54_residual_add requires BF16 inputs, got "
            f"hidden={hidden.dtype}, delta={delta.dtype}"
        )
    if tuple(hidden.shape) != tuple(delta.shape):
        raise ValueError(f"hidden shape {tuple(hidden.shape)} != delta shape {tuple(delta.shape)}")
    if hidden.device != delta.device:
        raise ValueError(f"hidden device {hidden.device} != delta device {delta.device}")
    if hidden.ndim < 1 or int(hidden.shape[-1]) != spec.hidden_size:
        raise ValueError(
            f"hidden last dimension must be {spec.hidden_size}, got shape {tuple(hidden.shape)}"
        )
    return (hidden.float() + delta.float()).to(torch.bfloat16)


def _validate_shell_callback(name: str, output: Any, reference: torch.Tensor) -> torch.Tensor:
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"{name} must return a Tensor, got {type(output).__name__}")
    if output.dtype != torch.bfloat16:
        raise TypeError(f"{name} must return BF16, got {output.dtype}")
    if tuple(output.shape) != tuple(reference.shape):
        raise ValueError(
            f"{name} returned shape {tuple(output.shape)}, expected {tuple(reference.shape)}"
        )
    if output.device != reference.device:
        raise ValueError(f"{name} returned device {output.device}, expected {reference.device}")
    if not output.is_contiguous():
        raise ValueError(f"{name} must return a contiguous tensor")
    return output


def _validate_norm_parameter_ids(
    norm_parameter_ids: Sequence[str],
) -> tuple[str, str]:
    if isinstance(norm_parameter_ids, (str, bytes)) or not isinstance(norm_parameter_ids, Sequence):
        raise TypeError("norm_parameter_ids must be a sequence of two parameter ids")
    if len(norm_parameter_ids) != 2:
        raise ValueError("norm_parameter_ids must contain exactly two parameter ids")
    input_id, post_id = norm_parameter_ids
    for parameter_id in (input_id, post_id):
        if not isinstance(parameter_id, str) or not parameter_id:
            raise ValueError("norm parameter ids must be non-empty strings")
    if input_id == post_id:
        raise ValueError("input and post norm parameter ids must be distinct")
    return input_id, post_id


def glm54_layer_shell(
    hidden: torch.Tensor,
    *,
    input_norm_weight: torch.Tensor,
    post_norm_weight: torch.Tensor,
    attn_fn: Any,
    mlp_fn: Any,
    logical_keys: torch.Tensor | None = None,
    norm_parameter_ids: Sequence[str] = (
        "input_layernorm",
        "post_attention_layernorm",
    ),
    spec: Glm54NormResidualSpec = GLM54_SPEC,
) -> torch.Tensor:
    """Pre-norm decoder layer shell: norm -> callback -> residual, twice.

    With ``logical_keys`` the two norms use ``glm54_canonical_rms_norm``.
    Frozen norm weights or grad-disabled calls (``torch.no_grad()`` /
    ``torch.inference_mode()``) take the row-wise forward/per-token-dx path
    inside that wrapper so they register no dangling canonical session uses.
    """

    _validate_spec(spec)
    if not isinstance(hidden, torch.Tensor):
        raise TypeError(f"hidden must be a Tensor, got {type(hidden).__name__}")
    if hidden.dtype != torch.bfloat16:
        raise TypeError(f"glm54_layer_shell requires BF16 hidden, got {hidden.dtype}")
    if hidden.ndim < 1 or int(hidden.shape[-1]) != spec.hidden_size:
        raise ValueError(
            f"hidden last dimension must be {spec.hidden_size}, got shape {tuple(hidden.shape)}"
        )
    if hidden.numel() == 0:
        raise ValueError("glm54_layer_shell requires T > 0 tokens")
    if hidden.device.type not in ("cpu", "cuda"):
        raise RuntimeError(
            f"glm54_layer_shell supports CPU gold and CUDA only, got device {hidden.device}"
        )
    if not callable(attn_fn):
        raise TypeError("attn_fn must be callable")
    if not callable(mlp_fn):
        raise TypeError("mlp_fn must be callable")
    eps = float(spec.rms_norm_eps)

    if logical_keys is not None:
        if not isinstance(logical_keys, torch.Tensor):
            raise TypeError(f"logical_keys must be a Tensor, got {type(logical_keys).__name__}")
        if logical_keys.ndim < 2:
            raise ValueError("logical_keys must have shape hidden.shape[:-1] + (2|3)")
        rows = hidden.numel() // int(hidden.shape[-1])
        leading_matches = tuple(logical_keys.shape[:-1]) == tuple(hidden.shape[:-1])
        flat_matches = logical_keys.ndim == 2 and int(logical_keys.shape[0]) == rows
        if not (leading_matches or flat_matches):
            raise ValueError(
                f"logical_keys leading shape {tuple(logical_keys.shape[:-1])} must "
                f"match hidden leading shape {tuple(hidden.shape[:-1])} or be [T, width]"
            )
        if int(logical_keys.shape[-1]) not in (2, 3):
            raise ValueError(f"logical key width must be 2 or 3, got {int(logical_keys.shape[-1])}")
        input_id, post_id = _validate_norm_parameter_ids(norm_parameter_ids)
        if active_session() is None:
            raise RuntimeError(
                "glm54_layer_shell with logical_keys requires an active canonical backward session"
            )
        row_keys = logical_keys.reshape(-1, int(logical_keys.shape[-1]))
        validate_logical_keys(
            row_keys,
            expected_rows=rows,
            device=hidden.device,
            require_active=True,
        )
        row_keys = row_keys.contiguous()

        def apply_norm(
            value: torch.Tensor, weight: torch.Tensor, parameter_id: str
        ) -> torch.Tensor:
            flat = value.contiguous().view(-1, int(value.shape[-1]))
            # Keys were validated once above for both norms; skip the public
            # wrapper's re-validation while keeping the input/weight checks.
            _validate_canonical_rms_norm_inputs(flat, weight, spec)
            out = _glm54_canonical_rms_norm_impl(
                flat,
                weight,
                row_keys,
                eps_f=eps,
                spec=spec,
                parameter_id=parameter_id,
            )
            return out.view(value.shape)

        x = apply_norm(hidden, input_norm_weight, input_id)
    else:
        input_id = post_id = ""
        x = glm54_rms_norm(hidden, input_norm_weight, eps=eps, spec=spec)

    attn = attn_fn(x)
    _validate_shell_callback("attn_fn", attn, hidden)
    hidden_attn = glm54_residual_add(hidden, attn, spec=spec)

    if logical_keys is not None:
        x2 = apply_norm(hidden_attn, post_norm_weight, post_id)
    else:
        x2 = glm54_rms_norm(hidden_attn, post_norm_weight, eps=eps, spec=spec)

    mlp = mlp_fn(x2)
    _validate_shell_callback("mlp_fn", mlp, hidden)
    return glm54_residual_add(hidden_attn, mlp, spec=spec)


__all__ = [
    "GLM54_HIDDEN_SIZE",
    "GLM54_LORA_ALPHA",
    "GLM54_LORA_RANK",
    "GLM54_RMS_NORM_EPS",
    "GLM54_SPEC",
    "GLM54_VOCAB_SIZE",
    "Glm54NormResidualSpec",
    "glm54_canonical_embedding",
    "glm54_canonical_rms_norm",
    "glm54_embedding",
    "glm54_layer_shell",
    "glm54_residual_add",
    "glm54_rms_norm",
    "validate_logical_keys",
]
