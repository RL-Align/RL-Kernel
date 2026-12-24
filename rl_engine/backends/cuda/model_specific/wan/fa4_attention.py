# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan 2.1/2.2 non-causal attention on the shared strict FA4 CuTe core.

The wrapper is deliberately thin: it validates the Wan shape contract, calls
``StrictFlashAttention4Core.forward_bshd_with_lse`` with the fixed non-causal
semantics, and verifies the returned provenance before exposing any tensor.
There is no materializing reference or SDPA fallback.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from rl_engine.backends.cuda.attention.deterministic_attn import (
    DeterministicAttentionCoreResult,
)
from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core
from rl_engine.contracts.operators.attention import (
    STRICT_ATTENTION_FA4_SCHEDULE_ID,
    STRICT_ATTENTION_PRODUCTION_CORE_ID,
    SplitKVMode,
    SplitKVSpec,
)

CONTRACT = "wan-attention-fa4-v1"
LEGAL_HEADS = (12, 24)
HEAD_DIM = 128
SCALE = 1.0 / math.sqrt(HEAD_DIM)
DEFAULT_BACKEND_ID = "flash_attention_4.cute"
_FA4_API_SOURCES = ("flash_attn.cute.interface", "vllm.vllm_flash_attn.cute.interface")
_MISSING = object()


def _strict_int(value: Any, expected: int) -> bool:
    return type(value) is int and value == expected


class WanAttentionFA4:
    """Strict Wan MHA wrapper over :class:`StrictFlashAttention4Core`."""

    def __init__(
        self,
        *,
        core: StrictFlashAttention4Core | None = None,
        split_kv: SplitKVSpec | None = None,
        deterministic: bool = True,
    ) -> None:
        if deterministic is not True:
            raise ValueError(
                f"WanAttentionFA4 requires deterministic=True; got {deterministic!r}"
            )
        if split_kv is None:
            requested = SplitKVSpec.disabled()
        elif isinstance(split_kv, SplitKVSpec):
            requested = split_kv
        else:
            raise ValueError(
                "WanAttentionFA4 split_kv must be a SplitKVSpec or None; "
                f"got {type(split_kv).__name__}"
            )
        if requested.mode is not SplitKVMode.DISABLED:
            raise ValueError(
                "WanAttentionFA4 requires Split-KV to be disabled; "
                f"got {requested.mode.value!r}"
            )

        self.requested_split_kv = requested
        if core is None:
            self._core = StrictFlashAttention4Core(split_kv=requested)
        else:
            if not isinstance(core, StrictFlashAttention4Core):
                raise ValueError(
                    "WanAttentionFA4 core injection requires a StrictFlashAttention4Core "
                    f"instance; got {type(core).__name__}"
                )
            self._core = core
        self._last_provenance: dict[str, object] | None = None
        self._validate_core_controls(operation="construction")

    @property
    def last_provenance(self) -> dict[str, object] | None:
        if self._last_provenance is None:
            return None
        return dict(self._last_provenance)

    def _validate_core_controls(self, *, operation: str) -> None:
        core = self._core

        def read(name: str) -> Any:
            value = getattr(core, name, _MISSING)
            if value is _MISSING:
                raise RuntimeError(
                    f"WanAttentionFA4 {operation} rejected core: missing control {name!r}"
                )
            return value

        def reject(name: str, value: Any, detail: str) -> RuntimeError:
            return RuntimeError(
                f"WanAttentionFA4 {operation} rejected core control {name}={value!r}: {detail}"
            )

        core_id = read("core_id")
        if not isinstance(core_id, str) or core_id != STRICT_ATTENTION_PRODUCTION_CORE_ID:
            raise reject(
                "core_id",
                core_id,
                f"expected {STRICT_ATTENTION_PRODUCTION_CORE_ID!r}",
            )
        schedule = read("strict_schedule")
        if not isinstance(schedule, str) or schedule != STRICT_ATTENTION_FA4_SCHEDULE_ID:
            raise reject(
                "strict_schedule",
                schedule,
                f"expected {STRICT_ATTENTION_FA4_SCHEDULE_ID!r}",
            )
        backend_id = read("backend_id")
        if not isinstance(backend_id, str) or backend_id != DEFAULT_BACKEND_ID:
            raise reject("backend_id", backend_id, f"expected {DEFAULT_BACKEND_ID!r}")
        num_splits = read("num_splits")
        if not _strict_int(num_splits, 1):
            raise reject("num_splits", num_splits, "expected strict integer 1")
        deterministic_backward = read("deterministic_backward")
        if deterministic_backward is not True:
            raise reject(
                "deterministic_backward",
                deterministic_backward,
                "expected True",
            )
        split_kv = read("split_kv")
        if not isinstance(split_kv, SplitKVSpec) or split_kv.mode is not SplitKVMode.DISABLED:
            raise reject("split_kv", split_kv, "expected SplitKVSpec mode 'disabled'")
        for name, expected in (
            ("merge_order", "global_block_index"),
            ("accum_dtype", "fp32"),
            ("downcast_at", "final_write"),
        ):
            value = read(name)
            if not isinstance(value, str) or value != expected:
                raise reject(name, value, f"expected {expected!r}")
        fallback = read("fallback")
        if fallback is not False:
            raise reject("fallback", fallback, "expected False")
        reference_only = read("reference_only")
        if reference_only is not False:
            raise reject("reference_only", reference_only, "expected False")
        production_ready = read("production_ready")
        if production_ready is not True:
            raise reject("production_ready", production_ready, "expected True")
        native_arithmetic = read("native_attention_arithmetic")
        if native_arithmetic is not True:
            raise reject(
                "native_attention_arithmetic",
                native_arithmetic,
                "expected True",
            )
        api_source = read("api_source")
        if not isinstance(api_source, str) or api_source not in _FA4_API_SOURCES:
            raise reject(
                "api_source",
                api_source,
                f"expected one of {_FA4_API_SOURCES!r}",
            )
        package_version = read("package_version")
        if not isinstance(package_version, str) or not package_version.strip():
            raise reject("package_version", package_version, "expected a non-empty string")
        if not callable(getattr(core, "forward_bshd_with_lse", None)):
            raise RuntimeError(
                f"WanAttentionFA4 {operation} rejected core: forward_bshd_with_lse is not callable"
            )

    @staticmethod
    def _validate_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        def fail(message: str) -> ValueError:
            return ValueError(f"WanAttentionFA4 {message}")

        for name, tensor in (("q", q), ("k", k), ("v", v)):
            if not isinstance(tensor, torch.Tensor):
                raise fail(f"{name} must be a torch.Tensor")
            if tensor.ndim != 4:
                raise fail(
                    f"{name} must be 4-D BSHD [B, S, H, {HEAD_DIM}]; "
                    f"got shape {tuple(tensor.shape)}"
                )
        if min(q.shape) < 1:
            raise fail(f"q must have non-empty B, Sq, H, D dimensions; got {tuple(q.shape)}")
        if min(k.shape) < 1 or min(v.shape) < 1:
            raise fail(
                f"k/v must have non-empty B, Skv, H, D dimensions; got k={tuple(k.shape)}, "
                f"v={tuple(v.shape)}"
            )
        for name, tensor in (("q", q), ("k", k), ("v", v)):
            if tensor.size(3) != HEAD_DIM:
                raise fail(f"{name} head_dim must be {HEAD_DIM}; got {tensor.size(3)}")
        if q.size(2) not in LEGAL_HEADS:
            raise fail(f"q heads must be one of {LEGAL_HEADS}; got {q.size(2)}")
        if k.size(2) != q.size(2) or v.size(2) != q.size(2):
            raise fail(
                "Wan self/cross attention is MHA and requires equal Q/K/V head counts; "
                f"got q={q.size(2)}, k={k.size(2)}, v={v.size(2)}"
            )
        if k.size(0) != q.size(0) or v.size(0) != q.size(0):
            raise fail(
                f"q/k/v batch sizes must match; got q={q.size(0)}, k={k.size(0)}, v={v.size(0)}"
            )
        if k.shape != v.shape:
            raise fail(
                f"k/v shapes must match exactly; got k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        for name, tensor in (("q", q), ("k", k), ("v", v)):
            if tensor.dtype is not torch.bfloat16:
                raise fail(f"{name} must use BF16; got {tensor.dtype}")
        for name, tensor in (("q", q), ("k", k), ("v", v)):
            if not tensor.is_cuda:
                raise fail(f"{name} must be a CUDA tensor; got device {tensor.device}")
        if not (q.device == k.device == v.device):
            raise fail(
                f"q/k/v must share one CUDA device; got q={q.device}, k={k.device}, v={v.device}"
            )

    @staticmethod
    def _require_field(provenance: dict[str, Any], key: str, *, operation: str) -> Any:
        if key not in provenance:
            raise RuntimeError(
                f"WanAttentionFA4 {operation} rejected core provenance: missing field {key!r}"
            )
        return provenance[key]

    @classmethod
    def _validate_result_provenance(
        cls,
        provenance: Any,
        *,
        kv_tokens: int,
        operation: str,
    ) -> None:
        if not isinstance(provenance, dict):
            raise RuntimeError(
                f"WanAttentionFA4 {operation} rejected core provenance: expected dict; "
                f"got {type(provenance).__name__}"
            )

        def require(key: str) -> Any:
            return cls._require_field(provenance, key, operation=operation)

        def reject(key: str, value: Any, detail: str) -> RuntimeError:
            return RuntimeError(
                f"WanAttentionFA4 {operation} rejected core provenance field {key}={value!r}: "
                f"{detail}"
            )

        for key, expected in (
            ("strict_core_id", STRICT_ATTENTION_PRODUCTION_CORE_ID),
            ("strict_schedule", STRICT_ATTENTION_FA4_SCHEDULE_ID),
            ("attention_backend", DEFAULT_BACKEND_ID),
            ("merge_order", "global_block_index"),
            ("accum_dtype", "fp32"),
            ("downcast_at", "final_write"),
        ):
            value = require(key)
            if not isinstance(value, str) or value != expected:
                raise reject(key, value, f"expected {expected!r}")

        api_source = require("fa_api_source")
        if not isinstance(api_source, str) or api_source not in _FA4_API_SOURCES:
            raise reject("fa_api_source", api_source, f"expected one of {_FA4_API_SOURCES!r}")
        package_version = require("fa_package_version")
        if not isinstance(package_version, str) or not package_version.strip():
            raise reject("fa_package_version", package_version, "expected a non-empty string")

        num_splits = require("num_splits")
        if not _strict_int(num_splits, 1):
            raise reject("num_splits", num_splits, "expected strict integer 1")
        deterministic_backward = require("deterministic_backward")
        if deterministic_backward is not True:
            raise reject("deterministic_backward", deterministic_backward, "expected True")

        split_kv = require("split_kv")
        if not isinstance(split_kv, dict):
            raise reject("split_kv", split_kv, "expected dict")

        def require_split(key: str) -> Any:
            if key not in split_kv:
                raise RuntimeError(
                    f"WanAttentionFA4 {operation} rejected core provenance: "
                    f"missing split_kv field {key!r}"
                )
            return split_kv[key]

        for key in ("requested_split_kv_policy", "actual_split_kv_policy"):
            value = require_split(key)
            if not isinstance(value, str) or value != "disabled":
                raise reject(f"split_kv.{key}", value, "expected 'disabled'")
        actual_split_kv_size = require_split("actual_split_kv_size")
        if actual_split_kv_size is not None:
            raise reject(
                "split_kv.actual_split_kv_size",
                actual_split_kv_size,
                "expected None",
            )
        actual_split_kv_count = require_split("actual_split_kv_count")
        if not _strict_int(actual_split_kv_count, 1):
            raise reject(
                "split_kv.actual_split_kv_count",
                actual_split_kv_count,
                "expected strict integer 1",
            )
        boundaries = require_split("actual_split_boundaries")
        if not (
            isinstance(boundaries, list)
            and len(boundaries) == 1
            and isinstance(boundaries[0], list)
            and len(boundaries[0]) == 2
            and type(boundaries[0][0]) is int
            and type(boundaries[0][1]) is int
            and boundaries[0][0] == 0
            and boundaries[0][1] == kv_tokens
        ):
            raise reject(
                "split_kv.actual_split_boundaries",
                boundaries,
                f"expected [[0, {kv_tokens}]]",
            )
        for key in ("split_kv_merge_order",):
            value = require_split(key)
            if not isinstance(value, str) or value != "global_block_index":
                raise reject(f"split_kv.{key}", value, "expected 'global_block_index'")
        for key, expected in (
            ("split_kv_accum_dtype", "fp32"),
            ("split_kv_downcast_at", "final_write"),
        ):
            value = require_split(key)
            if not isinstance(value, str) or value != expected:
                raise reject(f"split_kv.{key}", value, f"expected {expected!r}")
        split_kv_backend = require_split("split_kv_backend")
        if not isinstance(split_kv_backend, str) or not split_kv_backend.strip():
            raise reject("split_kv.split_kv_backend", split_kv_backend, "expected non-empty string")
        split_kv_fallback = require_split("split_kv_fallback")
        if split_kv_fallback is not False:
            raise reject("split_kv.split_kv_fallback", split_kv_fallback, "expected False")
        split_kv_fallback_reason = require_split("split_kv_fallback_reason")
        if split_kv_fallback_reason is not None:
            raise reject(
                "split_kv.split_kv_fallback_reason",
                split_kv_fallback_reason,
                "expected None",
            )

        for key in ("fallback", "reference_only"):
            value = require(key)
            if value is not False:
                raise reject(key, value, "expected False")
        fallback_reason = require("fallback_reason")
        if fallback_reason is not None:
            raise reject("fallback_reason", fallback_reason, "expected None")
        for key in ("native_attention_arithmetic", "production_ready"):
            value = require(key)
            if value is not True:
                raise reject(key, value, "expected True")

        dropout_p = require("dropout_p")
        if (
            isinstance(dropout_p, bool)
            or not isinstance(dropout_p, (int, float))
            or float(dropout_p) != 0.0
        ):
            raise reject("dropout_p", dropout_p, "expected 0.0")

    def forward_with_lse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> DeterministicAttentionCoreResult:
        self._validate_core_controls(operation="forward")
        self._validate_inputs(q, k, v)
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        result = self._core.forward_bshd_with_lse(
            q_c,
            k_c,
            v_c,
            causal=False,
            scale=SCALE,
            output_dtype=q_c.dtype,
        )
        if not isinstance(result, DeterministicAttentionCoreResult):
            raise RuntimeError(
                "WanAttentionFA4 forward rejected core result: expected "
                "DeterministicAttentionCoreResult"
            )
        out = result.out
        lse = result.lse
        if not isinstance(out, torch.Tensor) or not isinstance(lse, torch.Tensor):
            raise RuntimeError(
                "WanAttentionFA4 forward rejected core result: out and lse must be tensors"
            )
        if (
            tuple(out.shape) != tuple(q_c.shape)
            or out.dtype is not q_c.dtype
            or out.device != q_c.device
        ):
            raise RuntimeError(
                "WanAttentionFA4 forward rejected core result: out must match q shape, dtype, and "
                f"device; got out={tuple(out.shape)}/{out.dtype}/{out.device}, "
                f"q={tuple(q_c.shape)}/{q_c.dtype}/{q_c.device}"
            )
        expected_lse_shape = (q_c.size(0), q_c.size(2), q_c.size(1))
        if (
            tuple(lse.shape) != expected_lse_shape
            or lse.dtype is not torch.float32
            or lse.device != q_c.device
        ):
            raise RuntimeError(
                "WanAttentionFA4 forward rejected core result: lse must be FP32 "
                f"{expected_lse_shape}; got {tuple(lse.shape)}/{lse.dtype}/{lse.device}"
            )
        self._validate_result_provenance(
            result.provenance,
            kv_tokens=k_c.size(1),
            operation="forward",
        )
        merged = dict(result.provenance)
        merged.update(
            {
                "contract": CONTRACT,
                "wrapper": "WanAttentionFA4",
                "heads": q_c.size(2),
                "q_tokens": q_c.size(1),
                "kv_tokens": k_c.size(1),
                "batch": q_c.size(0),
                "causal": False,
                "scale": SCALE,
                "dtype": "bf16",
                "backend_id": DEFAULT_BACKEND_ID,
            }
        )
        self._last_provenance = merged
        # The attention-domain LSE is auxiliary evidence only; keep it
        # non-differentiable and independent of the out gradient path.
        return DeterministicAttentionCoreResult(out=out, lse=lse.detach(), provenance=merged)

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.forward_with_lse(q, k, v).out

    def readback(self) -> dict[str, object]:
        self._validate_core_controls(operation="readback")
        core = self._core
        return {
            "contract": CONTRACT,
            "wrapper": "WanAttentionFA4",
            "strict_core_id": core.core_id,
            "strict_schedule": core.strict_schedule,
            "backend_id": core.backend_id,
            "attention_backend": core.backend_id,
            "fa_api_source": core.api_source,
            "fa_package_version": core.package_version,
            "api_source": core.api_source,
            "package_version": core.package_version,
            "num_splits": core.num_splits,
            "deterministic_backward": core.deterministic_backward,
            "split_kv": self.requested_split_kv.to_dict(),
            "split_kv_policy": self.requested_split_kv.mode.value,
            "merge_order": core.merge_order,
            "accum_dtype": core.accum_dtype,
            "downcast_at": core.downcast_at,
            "fallback": core.fallback,
            "reference_only": core.reference_only,
            "production_ready": core.production_ready,
            "native_attention_arithmetic": core.native_attention_arithmetic,
            "causal": False,
            "scale": SCALE,
            "legal_heads": list(LEGAL_HEADS),
            "head_dim": HEAD_DIM,
            "dtype": "bf16",
        }


_DEFAULT_WRAPPER: WanAttentionFA4 | None = None


def _default_wrapper() -> WanAttentionFA4:
    global _DEFAULT_WRAPPER
    if _DEFAULT_WRAPPER is None:
        _DEFAULT_WRAPPER = WanAttentionFA4()
    return _DEFAULT_WRAPPER


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Run strict Wan attention through the process-default lazy wrapper."""

    return _default_wrapper()(q, k, v)


def forward_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> DeterministicAttentionCoreResult:
    """Run strict Wan attention and return ``(out, lse)`` provenance."""

    return _default_wrapper().forward_with_lse(q, k, v)


def readback() -> dict[str, object]:
    """Return the default wrapper's static strict configuration without running attention."""

    return _default_wrapper().readback()


__all__ = [
    "CONTRACT",
    "DEFAULT_BACKEND_ID",
    "HEAD_DIM",
    "LEGAL_HEADS",
    "SCALE",
    "WanAttentionFA4",
    "attention",
    "forward_with_lse",
    "readback",
]
