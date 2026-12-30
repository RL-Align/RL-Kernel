# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType, SimpleNamespace
from typing import Any, Callable

import torch

from rl_engine.backends.cuda.attention.deterministic_attn import (
    DeterministicAttentionCoreResult,
    RLKernelDeterministicAttentionCore,
)
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.contracts.operators.attention import (
    STRICT_ATTENTION_FA4_SCHEDULE_ID,
    STRICT_ATTENTION_PRODUCTION_CORE_ID,
    SplitKVMode,
    SplitKVSpec,
)
from rl_engine.utils.logger import logger

_FA4_API_SOURCE = "flash_attn.cute.interface"
_FA4_COMPAT_API_SOURCE = "vllm.vllm_flash_attn.cute.interface"
_FA4_API_SOURCES = (_FA4_API_SOURCE, _FA4_COMPAT_API_SOURCE)
_FA4_REQUIRED_PARAMETERS = frozenset(
    {"softmax_scale", "causal", "num_splits", "pack_gqa", "deterministic", "return_lse"}
)
_FA4_PAGED_REQUIRED_PARAMETERS = _FA4_REQUIRED_PARAMETERS | frozenset(
    {"page_table", "seqused_k", "max_seqlen_k"}
)


class StrictFlashAttentionUnavailable(RuntimeError):
    """Raised when the exact FlashAttention production contract is unavailable."""


def _load_fa4_cute_module() -> tuple[Any, Callable[..., Any], str, str]:
    errors: list[str] = []
    for api_source in _FA4_API_SOURCES:
        try:
            module = importlib.import_module(api_source)
            op = module.flash_attn_func
        except (AttributeError, ImportError, OSError, RuntimeError) as exc:
            errors.append(f"{api_source}: {exc}")
            continue

        package_name = "vllm" if api_source == _FA4_COMPAT_API_SOURCE else "flash-attn"
        try:
            package_version = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            package_version = "unknown"
        return module, op, package_version, api_source

    raise StrictFlashAttentionUnavailable(
        "strict CUDA Attention requires a FlashAttention CuTe API; tried "
        + ", ".join(_FA4_API_SOURCES)
        + (f" ({'; '.join(errors)})" if errors else "")
    )


@lru_cache(maxsize=8)
def _accepts_keyword(op: Callable[..., Any], name: str) -> bool:
    try:
        parameters = inspect.signature(op).parameters
    except (TypeError, ValueError) as exc:
        raise StrictFlashAttentionUnavailable(
            "cannot inspect the FlashAttention CuTe API signature"
        ) from exc
    parameter = parameters.get(name)
    return (
        parameter is not None
        and parameter.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ) or any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())


@lru_cache(maxsize=8)
def _load_fa4_config_module(api_source: str) -> Any | None:
    package = api_source.rsplit(".", 1)[0]
    try:
        return importlib.import_module(f"{package}.config")
    except (AttributeError, ImportError, OSError, RuntimeError):
        return None


@lru_cache(maxsize=64)
def _callable_parameters(target: Any) -> frozenset[str] | None:
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return None
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return None
    return frozenset(parameters)


def _build_fwd_heuristic_inputs(inputs_cls: Any | None, **fields: Any) -> Any:
    if inputs_cls is None:
        return SimpleNamespace(**fields)
    allowed = _callable_parameters(inputs_cls)
    filtered = fields if allowed is None else {k: v for k, v in fields.items() if k in allowed}
    return inputs_cls(**filtered)


def _validate_candidate_tile(
    *,
    select_fwd_config: Callable[..., Any],
    validate_fwd_config: Callable[..., Any] | None,
    inputs_cls: Any | None,
    paged_fields: dict[str, Any],
    candidate_m: int,
    target_n: int,
) -> tuple[int, int] | None:
    candidate_inputs = _build_fwd_heuristic_inputs(
        inputs_cls,
        **{
            **paged_fields,
            "requested_tile_m": candidate_m,
            "requested_tile_n": target_n,
            "requested_use_swapab": False,
        },
    )
    try:
        candidate_cfg = select_fwd_config(candidate_inputs)
        if validate_fwd_config is not None:
            validate_fwd_config(candidate_cfg, candidate_inputs)
    except (RuntimeError, TypeError, ValueError):
        return None
    if bool(getattr(candidate_cfg, "use_swapab", False)):
        return None
    resolved_m = int(getattr(candidate_cfg, "tile_m", candidate_m))
    resolved_n = int(getattr(candidate_cfg, "tile_n", target_n))
    if resolved_n != target_n:
        return None
    return (resolved_m, resolved_n)


def _resolve_paged_decode_tile_mn_uncached(
    *,
    config_module: Any | None,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    page_size: int | None,
    capability: tuple[int, int],
    num_sms: int,
    num_splits: int,
    deterministic: bool,
    has_softcap: bool,
    has_window: bool,
) -> tuple[int, int] | None:
    if dtype not in (torch.bfloat16, torch.float16) or q_heads <= 0 or kv_heads <= 0:
        return None
    if config_module is None:
        # CPU-only or FA2 environments lack flash_attn.cute.config; preserve the
        # validated SM90 small-query-tile decode schedule for injected decode tests.
        if capability[0] == 9 and head_dim <= 128:
            return (64, 128)
        return None

    select_fwd_config = getattr(config_module, "select_fwd_config", None)
    if not callable(select_fwd_config):
        return None
    validate_fwd_config = getattr(config_module, "validate_fwd_config", None)
    if not callable(validate_fwd_config):
        validate_fwd_config = None
    inputs_cls = getattr(config_module, "FwdHeuristicInputs", None)

    common_fields = {
        "device_arch": capability[0] * 10 + capability[1],
        "num_sms": num_sms,
        "dtype": str(dtype),
        "head_dim": head_dim,
        "head_dim_v": head_dim,
        "num_heads": q_heads,
        "num_heads_kv": kv_heads,
        "batch_size": 1,
        "local": has_window,
        "pack_gqa": q_heads > kv_heads,
        "has_score_mod": has_softcap,
        "has_softcap": has_softcap,
        "has_window": has_window,
        "has_lse": True,
        "requested_tile_m": None,
        "requested_tile_n": None,
        "requested_num_splits": num_splits,
        "requested_use_swapab": None,
        "deterministic": deterministic,
    }
    dense_fields = {
        **common_fields,
        "total_q": 128,
        "total_k": 128,
        "max_seqlen_q": 128,
        "max_seqlen_k": 128,
        "causal": True,
        "page_size": None,
        "requires_grad": deterministic,
    }
    try:
        dense_cfg = select_fwd_config(_build_fwd_heuristic_inputs(inputs_cls, **dense_fields))
    except (RuntimeError, TypeError, ValueError):
        return None
    dense_tile_m = int(dense_cfg.tile_m)
    dense_tile_n = int(dense_cfg.tile_n)

    paged_seqlen_k = max(128, page_size or 128)
    paged_fields = {
        **common_fields,
        "total_q": 1,
        "total_k": paged_seqlen_k,
        "max_seqlen_q": 1,
        "max_seqlen_k": paged_seqlen_k,
        "causal": False,
        "has_seqused_k": True,
        "page_size": page_size,
        "requires_grad": False,
    }
    try:
        paged_cfg = select_fwd_config(_build_fwd_heuristic_inputs(inputs_cls, **paged_fields))
    except (RuntimeError, TypeError, ValueError):
        return None

    paged_tile_n = int(paged_cfg.tile_n)
    paged_use_swapab = bool(getattr(paged_cfg, "use_swapab", False))
    candidate_ms = (64, dense_tile_m) if dense_tile_m != 64 else (64,)
    for candidate_m in candidate_ms:
        resolved = _validate_candidate_tile(
            select_fwd_config=select_fwd_config,
            validate_fwd_config=validate_fwd_config,
            inputs_cls=inputs_cls,
            paged_fields=paged_fields,
            candidate_m=candidate_m,
            target_n=dense_tile_n,
        )
        if resolved is None:
            continue
        if (
            not paged_use_swapab
            and paged_tile_n == dense_tile_n
            and resolved[0] >= int(paged_cfg.tile_m)
        ):
            return None
        return resolved
    return None


@lru_cache(maxsize=256)
def _resolve_paged_decode_tile_mn_cached(
    config_module: Any | None,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    page_size: int | None,
    capability: tuple[int, int],
    num_sms: int,
    num_splits: int,
    deterministic: bool,
    has_softcap: bool,
    has_window: bool,
) -> tuple[int, int] | None:
    return _resolve_paged_decode_tile_mn_uncached(
        config_module=config_module,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        page_size=page_size,
        capability=capability,
        num_sms=num_sms,
        num_splits=num_splits,
        deterministic=deterministic,
        has_softcap=has_softcap,
        has_window=has_window,
    )


def resolve_paged_decode_tile_mn(
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    page_size: int | None,
    capability: tuple[int, int],
    num_sms: int = 132,
    num_splits: int = 1,
    deterministic: bool = True,
    has_softcap: bool = False,
    has_window: bool = False,
    api_source: str = _FA4_API_SOURCE,
    config_module: Any | None = None,
) -> tuple[int, int] | None:
    """Resolve an architecture-neutral paged decode ``tile_mn`` aligned with dense ``tile_n``."""

    resolved_module = (
        _load_fa4_config_module(api_source) if config_module is None else config_module
    )
    try:
        hash(resolved_module)
    except TypeError:
        return _resolve_paged_decode_tile_mn_uncached(
            config_module=resolved_module,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            page_size=page_size,
            capability=capability,
            num_sms=num_sms,
            num_splits=num_splits,
            deterministic=deterministic,
            has_softcap=has_softcap,
            has_window=has_window,
        )
    return _resolve_paged_decode_tile_mn_cached(
        resolved_module,
        q_heads,
        kv_heads,
        head_dim,
        dtype,
        page_size,
        capability,
        num_sms,
        num_splits,
        deterministic,
        has_softcap,
        has_window,
    )


@dataclass(frozen=True)
class _PagedCall:
    """What one paged launch needs besides its tensors; equal for every layer of a forward."""

    key: tuple[Any, ...]
    op: Callable[..., Any]
    kwargs: Mapping[str, Any]
    forwards_out: bool
    provenance: Mapping[str, Any]


class StrictFlashAttention4Core:
    """Shared CUDA production core with the reduction-affecting FA4 knobs fixed."""

    core_id = STRICT_ATTENTION_PRODUCTION_CORE_ID
    strict_schedule = STRICT_ATTENTION_FA4_SCHEDULE_ID
    backend_id = "flash_attention_4.cute"
    api_source = _FA4_API_SOURCE
    merge_order = "global_block_index"
    accum_dtype = "fp32"
    downcast_at = "final_write"
    fallback = False
    native_attention_arithmetic = True
    production_ready = True
    reference_only = False
    num_splits = 1
    deterministic_backward = True

    def __init__(
        self,
        *,
        split_kv: SplitKVSpec | None = None,
        _op: Callable[..., Any] | None = None,
        _paged_op: Callable[..., Any] | None = None,
        _package_version: str | None = None,
        _config_module: Any | None = None,
        _device_capability: tuple[int, int] | None = None,
    ) -> None:
        requested = SplitKVSpec.disabled() if split_kv is None else split_kv
        if not isinstance(requested, SplitKVSpec):
            raise TypeError("split_kv must be a SplitKVSpec")
        if requested.mode is not SplitKVMode.DISABLED:
            raise ValueError("strict FA4 Attention requires Split-KV to be disabled")
        fa4_module: Any | None = None
        if _op is None:
            fa4_module, op, package_version, api_source = _load_fa4_cute_module()
            paged_op = getattr(fa4_module, "flash_attn_varlen_func", None)
        else:
            op = _op
            paged_op = _paged_op
            package_version = "test-double" if _package_version is None else _package_version
            api_source = _FA4_API_SOURCE
        self._validate_api(op)
        if paged_op is not None:
            self._validate_paged_api(paged_op)
        self.split_kv = requested
        self.package_version = package_version
        self.api_source = api_source
        self._op = op
        self._paged_op = paged_op
        self._config_module = _config_module
        self._device_capability = _device_capability
        self._paged_decode_fwd: Callable[..., Any] | None = None
        if fa4_module is not None:
            # Align paged decode's KV tile_n with dense training (and prefer smaller valid
            # query tiles) without altering SplitKV, GQA packing, or FP32 accumulation.
            fwd = getattr(fa4_module, "_flash_attn_fwd", None)
            if callable(fwd) and "tile_mn" in inspect.signature(fwd).parameters:
                self._paged_decode_fwd = fwd
        self._validated_position_layouts: dict[tuple[Any, ...], None] = {}
        self._paged_call: _PagedCall | None = None

    def _validate_positions_cached(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        *,
        causal: bool,
        query_position_ids: torch.Tensor | None,
        key_position_ids: torch.Tensor | None,
    ) -> None:
        key = (
            tuple(q.shape),
            tuple(k.shape),
            bool(causal),
            (
                None
                if query_position_ids is None
                else (
                    query_position_ids.data_ptr(),
                    int(query_position_ids._version),
                    tuple(query_position_ids.shape),
                )
            ),
            (
                None
                if key_position_ids is None
                else (
                    key_position_ids.data_ptr(),
                    int(key_position_ids._version),
                    tuple(key_position_ids.shape),
                )
            ),
        )
        if key in self._validated_position_layouts:
            return
        RLKernelDeterministicAttentionCore._validate_positions(
            q,
            k,
            causal=causal,
            query_position_ids=query_position_ids,
            key_position_ids=key_position_ids,
        )
        if len(self._validated_position_layouts) >= 128:
            self._validated_position_layouts.pop(next(iter(self._validated_position_layouts)))
        self._validated_position_layouts[key] = None

    @classmethod
    def precompile_training(
        cls,
        *,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        sequence_length: int = 512,
    ) -> None:
        """Compile strict training FA4 forward/backward before timing.

        FA4 CuTe compiles its forward kernel on the first invocation and its
        deterministic backward kernel on the first autograd backward.  A
        one-step RL workload would otherwise charge both compilations to
        Vime's ``actor_train`` timer.  These isolated tensors exercise the
        same Qwen-style GQA and multi-block shape class without touching model
        tensors, RNG state, or distributed collectives.
        """
        if torch.version.hip is not None:
            raise StrictFlashAttentionUnavailable("FA4 CUDA precompile is unavailable on ROCm")
        if not torch.cuda.is_available():
            raise StrictFlashAttentionUnavailable(
                "FA4 CUDA precompile requires an available CUDA device"
            )
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("strict FA4 training precompile requires FP16 or BF16")
        if q_heads <= 0 or kv_heads <= 0 or q_heads % kv_heads != 0:
            raise ValueError("Q/KV head counts must be positive and GQA-compatible")
        if head_dim <= 0 or sequence_length <= 0:
            raise ValueError("head_dim and sequence_length must be positive")

        target = torch.device("cuda", torch.cuda.current_device()) if device is None else device
        if target.type != "cuda":
            raise ValueError("strict FA4 training precompile requires a CUDA device")

        core = cls()
        # Zeros deliberately avoid consuming RNG state.  The tensors are
        # independent from the model and only populate FA4's process-local
        # JIT caches.
        q = torch.zeros(
            (1, sequence_length, q_heads, head_dim),
            dtype=dtype,
            device=target,
            requires_grad=True,
        )
        k = torch.zeros(
            (1, sequence_length, kv_heads, head_dim),
            dtype=dtype,
            device=target,
            requires_grad=True,
        )
        v = torch.zeros_like(k, requires_grad=True)
        positions = torch.arange(sequence_length, dtype=torch.int64, device=target).expand(1, -1)
        with torch.enable_grad():
            result = core.forward_bshd_with_lse(
                q,
                k,
                v,
                causal=True,
                scale=head_dim**-0.5,
                query_position_ids=positions,
                key_position_ids=positions,
                output_dtype=dtype,
            )
            result.out.sum().backward()
            if core._paged_op is not None:
                half = sequence_length // 2
                cu_seqlens = torch.tensor(
                    (0, half, sequence_length), dtype=torch.int32, device=target
                )
                packed = core.forward_varlen_with_lse(
                    q[0],
                    k[0],
                    v[0],
                    cu_seqlens=cu_seqlens,
                    max_seqlen=sequence_length - half,
                    causal=True,
                    scale=head_dim**-0.5,
                    output_dtype=dtype,
                )
                packed.out.sum().backward()
                del packed, cu_seqlens
        torch.cuda.synchronize(target)
        del result, q, k, v, positions, core

    @staticmethod
    def _validate_api(op: Callable[..., Any]) -> None:
        try:
            parameters = inspect.signature(op).parameters
        except (TypeError, ValueError) as exc:
            raise StrictFlashAttentionUnavailable(
                "cannot inspect the FlashAttention CuTe API signature"
            ) from exc
        missing = sorted(_FA4_REQUIRED_PARAMETERS.difference(parameters))
        if missing:
            raise StrictFlashAttentionUnavailable(
                "FlashAttention CuTe API is missing strict controls: " + ", ".join(missing)
            )

    @staticmethod
    def _validate_paged_api(op: Callable[..., Any]) -> None:
        try:
            parameters = inspect.signature(op).parameters
        except (TypeError, ValueError) as exc:
            raise StrictFlashAttentionUnavailable(
                "cannot inspect the FlashAttention CuTe paged API signature"
            ) from exc
        missing = sorted(_FA4_PAGED_REQUIRED_PARAMETERS.difference(parameters))
        if missing:
            raise StrictFlashAttentionUnavailable(
                "FlashAttention CuTe paged API is missing strict controls: " + ", ".join(missing)
            )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs: Any,
    ) -> DeterministicAttentionCoreResult:
        return self.forward_with_lse(q, k, v, **kwargs)

    def forward_with_lse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool = True,
        scale: float | None = None,
        key_padding_mask: torch.Tensor | None = None,
        query_position_ids: torch.Tensor | None = None,
        key_position_ids: torch.Tensor | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> DeterministicAttentionCoreResult:
        self._validate_inputs(q, k, v, key_padding_mask)
        self._validate_positions_cached(
            q,
            k,
            causal=causal,
            query_position_ids=query_position_ids,
            key_position_ids=key_position_ids,
        )
        resolved_dtype = q.dtype if output_dtype is None else output_dtype
        if resolved_dtype != q.dtype:
            raise ValueError("strict Attention output_dtype must match the Q/K/V input dtype")

        q_fa = q.transpose(1, 2).contiguous()
        k_fa = k.transpose(1, 2).contiguous()
        v_fa = v.transpose(1, 2).contiguous()
        result = self.forward_bshd_with_lse(
            q_fa,
            k_fa,
            v_fa,
            causal=causal,
            scale=scale,
            key_padding_mask=key_padding_mask,
            query_position_ids=query_position_ids,
            key_position_ids=key_position_ids,
            output_dtype=resolved_dtype,
        )
        return DeterministicAttentionCoreResult(
            out=result.out.transpose(1, 2).contiguous(),
            lse=result.lse,
            provenance=result.provenance,
        )

    def forward_bshd_with_lse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool = True,
        scale: float | None = None,
        key_padding_mask: torch.Tensor | None = None,
        query_position_ids: torch.Tensor | None = None,
        key_position_ids: torch.Tensor | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> DeterministicAttentionCoreResult:
        """Run strict FA4 on tensors already laid out as [B, S, H, D]."""
        self._validate_bshd_inputs(q, k, v, key_padding_mask)
        self._validate_positions_cached(
            q.transpose(1, 2),
            k.transpose(1, 2),
            causal=causal,
            query_position_ids=query_position_ids,
            key_position_ids=key_position_ids,
        )
        resolved_dtype = q.dtype if output_dtype is None else output_dtype
        if resolved_dtype != q.dtype:
            raise ValueError("strict Attention output_dtype must match the Q/K/V input dtype")

        result = self._op(
            q,
            k,
            v,
            softmax_scale=scale,
            causal=causal,
            num_splits=self.num_splits,
            pack_gqa=q.size(2) > k.size(2),
            deterministic=self.deterministic_backward,
            return_lse=True,
        )
        if not isinstance(result, tuple) or len(result) != 2:
            raise StrictFlashAttentionUnavailable(
                "FlashAttention CuTe must return exactly (out, lse) when return_lse=True"
            )
        out_fa, lse = result
        if not isinstance(out_fa, torch.Tensor) or not isinstance(lse, torch.Tensor):
            raise StrictFlashAttentionUnavailable("FlashAttention CuTe returned non-tensor output")
        expected_out_shape = q.shape
        expected_lse_shape = (q.size(0), q.size(2), q.size(1))
        if tuple(out_fa.shape) != expected_out_shape:
            raise StrictFlashAttentionUnavailable(
                f"FlashAttention output must have shape {tuple(expected_out_shape)}"
            )
        if tuple(lse.shape) != expected_lse_shape:
            raise StrictFlashAttentionUnavailable(
                f"FlashAttention LSE must have shape {expected_lse_shape}"
            )
        if out_fa.dtype != resolved_dtype:
            raise StrictFlashAttentionUnavailable(
                "FlashAttention output dtype does not match the requested output dtype"
            )
        if lse.dtype != torch.float32:
            raise StrictFlashAttentionUnavailable(
                "FlashAttention attention-domain LSE must be FP32"
            )

        return DeterministicAttentionCoreResult(
            out=out_fa,
            lse=lse.contiguous(),
            provenance={
                "strict_core_id": self.core_id,
                "strict_schedule": self.strict_schedule,
                "attention_backend": self.backend_id,
                "fa_api_source": self.api_source,
                "fa_package_version": self.package_version,
                "num_splits": self.num_splits,
                "deterministic_backward": self.deterministic_backward,
                "dropout_p": 0.0,
                "split_kv": self.split_kv.resolve(k.size(1), backend=self.backend_id).to_dict(),
                "merge_order": self.merge_order,
                "accum_dtype": self.accum_dtype,
                "downcast_at": self.downcast_at,
                "fallback": self.fallback,
                "fallback_reason": None,
                "native_attention_arithmetic": self.native_attention_arithmetic,
                "production_ready": self.production_ready,
                "reference_only": self.reference_only,
            },
        )

    @property
    def supports_varlen(self) -> bool:
        """Whether this FA4 has ``flash_attn_varlen_func``; some builds are dense-only."""
        return self._paged_op is not None

    def forward_varlen_with_lse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        causal: bool = True,
        scale: float | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> DeterministicAttentionCoreResult:
        """Run strict FA4 once over packed [T, H, D] sequences.

        Every sequence keeps its own query/key blocks, so output, LSE and the
        deterministic backward are bitwise equal to the per-length batched
        launch while avoiding its stack/transpose copies.
        """

        if self._paged_op is None:
            raise StrictFlashAttentionUnavailable(
                "strict packed Attention requires flash_attn_varlen_func"
            )
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError("strict packed Attention expects [T, H, D] Q/K/V")
        if q.size(0) != k.size(0) or k.shape != v.shape:
            raise ValueError("strict packed self-Attention requires matching Q/K/V tokens")
        if q.size(-1) != k.size(-1) or q.size(1) % k.size(1):
            raise ValueError("strict packed Attention requires GQA-compatible Q/K/V heads")
        if q.dtype not in (torch.float16, torch.bfloat16) or not (q.dtype == k.dtype == v.dtype):
            raise ValueError("strict packed Attention requires matching FP16 or BF16 Q/K/V")
        if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
            raise ValueError("strict packed Attention requires Q/K/V on one CUDA device")
        if (
            not isinstance(cu_seqlens, torch.Tensor)
            or cu_seqlens.ndim != 1
            or cu_seqlens.numel() < 2
            or cu_seqlens.dtype != torch.int32
            or cu_seqlens.device != q.device
        ):
            raise ValueError("strict packed Attention cu_seqlens must be int32 on the Q device")
        if isinstance(max_seqlen, bool) or not isinstance(max_seqlen, int) or max_seqlen <= 0:
            raise ValueError("strict packed Attention max_seqlen must be a positive int")
        resolved_dtype = q.dtype if output_dtype is None else output_dtype
        if resolved_dtype != q.dtype:
            raise ValueError("strict Attention output_dtype must match the Q/K/V input dtype")

        result = self._paged_op(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=scale,
            causal=causal,
            num_splits=self.num_splits,
            pack_gqa=q.size(1) > k.size(1),
            deterministic=self.deterministic_backward,
            return_lse=True,
        )
        if not isinstance(result, tuple) or len(result) != 2:
            raise StrictFlashAttentionUnavailable(
                "FlashAttention CuTe must return exactly (out, lse) when return_lse=True"
            )
        out_fa, lse = result
        expected_lse_shape = (q.size(1), q.size(0))
        if not isinstance(out_fa, torch.Tensor) or tuple(out_fa.shape) != tuple(q.shape):
            raise StrictFlashAttentionUnavailable(
                f"packed FlashAttention output must have shape {tuple(q.shape)}"
            )
        if not isinstance(lse, torch.Tensor) or tuple(lse.shape) != expected_lse_shape:
            raise StrictFlashAttentionUnavailable(
                f"packed FlashAttention LSE must have shape {expected_lse_shape}"
            )
        if out_fa.dtype != resolved_dtype or lse.dtype != torch.float32:
            raise StrictFlashAttentionUnavailable(
                "packed FlashAttention returned an incompatible output dtype"
            )
        return DeterministicAttentionCoreResult(
            out=out_fa,
            lse=lse,
            provenance={
                "strict_core_id": self.core_id,
                "strict_schedule": self.strict_schedule,
                "attention_backend": f"{self.backend_id}.varlen",
                "fa_api_source": self.api_source,
                "fa_package_version": self.package_version,
                "num_splits": self.num_splits,
                "deterministic_backward": self.deterministic_backward,
                "dropout_p": 0.0,
                "split_kv": self.split_kv.resolve(max_seqlen, backend=self.backend_id).to_dict(),
                "merge_order": self.merge_order,
                "accum_dtype": self.accum_dtype,
                "downcast_at": self.downcast_at,
                "kv_layout": "packed_varlen_thd",
                "fallback": False,
                "fallback_reason": None,
                "native_attention_arithmetic": True,
                "production_ready": True,
                "reference_only": False,
            },
        )

    def forward_paged_bshd_with_lse(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        page_table: torch.Tensor,
        seqused_k: torch.Tensor,
        max_seqlen_k: int,
        scale: float | None = None,
        output_dtype: torch.dtype | None = None,
        out: torch.Tensor | None = None,
    ) -> DeterministicAttentionCoreResult:
        """Run the strict FA4 schedule directly over a paged KV cache."""

        # The layers of one model forward differ only in their tensors. Everything the checks and
        # the kernel choice read is in this key, so only the first layer pays for them.
        key = (
            q.shape,
            q.dtype,
            q.device,
            k_cache.shape,
            k_cache.dtype,
            k_cache.device,
            v_cache.shape,
            v_cache.dtype,
            v_cache.device,
            page_table.shape,
            page_table.dtype,
            page_table.device,
            seqused_k.shape,
            seqused_k.dtype,
            seqused_k.device,
            max_seqlen_k,
            scale,
            output_dtype,
            None if out is None else (out.shape, out.dtype, out.device, out.is_contiguous()),
            q.requires_grad or k_cache.requires_grad or v_cache.requires_grad,
            self._paged_op,
            self._paged_decode_fwd,
            self._device_capability,
        )
        compiling = torch._dynamo.is_compiling()
        call = None if compiling else self._paged_call
        known = call is not None and call.key == key
        if call is None or not known:
            call = self._prepare_paged_call(
                key,
                q,
                k_cache,
                v_cache,
                page_table=page_table,
                seqused_k=seqused_k,
                max_seqlen_k=max_seqlen_k,
                scale=scale,
                output_dtype=output_dtype,
                out=out,
            )
        out_kwargs = {"out": out} if call.forwards_out else {}
        out_fa, lse, *_ = call.op(
            q,
            k_cache,
            v_cache,
            page_table=page_table,
            seqused_k=seqused_k,
            **call.kwargs,
            **out_kwargs,
        )
        if not known:
            self._validate_paged_result(q, out_fa, lse)
            # Kept only after a launch that passed every check.
            if not compiling:
                self._paged_call = call
        if call.forwards_out:
            assert out is not None
            if out_fa.data_ptr() != out.data_ptr():
                raise StrictFlashAttentionUnavailable(
                    "paged FlashAttention did not write to the requested output buffer"
                )
        elif out is not None:
            out.copy_(out_fa)
            out_fa = out
        return DeterministicAttentionCoreResult(
            out=out_fa,
            lse=lse.contiguous(),
            provenance=call.provenance,
        )

    def _prepare_paged_call(
        self,
        key: tuple[Any, ...],
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        page_table: torch.Tensor,
        seqused_k: torch.Tensor,
        max_seqlen_k: int,
        scale: float | None,
        output_dtype: torch.dtype | None,
        out: torch.Tensor | None,
    ) -> _PagedCall:
        """Check the inputs and choose the kernel for one paged signature."""

        if self._paged_op is None:
            raise StrictFlashAttentionUnavailable(
                "strict paged Attention requires flash_attn_varlen_func"
            )
        self._validate_paged_bshd_inputs(
            q,
            k_cache,
            v_cache,
            page_table=page_table,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
        )
        resolved_dtype = q.dtype if output_dtype is None else output_dtype
        if resolved_dtype != q.dtype:
            raise ValueError("strict Attention output_dtype must match the Q/K/V input dtype")
        if out is not None:
            if out.shape != q.shape:
                raise ValueError("paged Attention out must have the same shape as q")
            if out.dtype != resolved_dtype or out.device != q.device:
                raise ValueError("paged Attention out must match the requested dtype and device")
            if not out.is_contiguous():
                raise ValueError("paged Attention out must be contiguous")

        kwargs: dict[str, Any] = {
            "max_seqlen_k": max_seqlen_k,
            "softmax_scale": scale,
            "causal": False,
            "num_splits": self.num_splits,
            "pack_gqa": q.size(2) > k_cache.size(2),
            "deterministic": self.deterministic_backward,
            "return_lse": True,
        }
        can_align_decode_tile = (
            self._paged_decode_fwd is not None
            and q.size(1) == 1
            and q.size(-1) == v_cache.size(-1)
            and not q.requires_grad
            and not k_cache.requires_grad
            and not v_cache.requires_grad
        )
        tile_mn: tuple[int, int] | None = None
        if can_align_decode_tile:
            capability = self._device_capability
            num_sms = 132
            if q.device.type == "cuda":
                if capability is None:
                    device_capability = torch.cuda.get_device_capability(q.device)
                    capability = (int(device_capability[0]), int(device_capability[1]))
                num_sms = int(
                    getattr(
                        torch.cuda.get_device_properties(q.device),
                        "multi_processor_count",
                        132,
                    )
                )
            if capability is not None:
                tile_mn = resolve_paged_decode_tile_mn(
                    q_heads=int(q.size(2)),
                    kv_heads=int(k_cache.size(2)),
                    head_dim=int(q.size(-1)),
                    dtype=q.dtype,
                    page_size=int(k_cache.size(1)),
                    capability=capability,
                    num_sms=num_sms,
                    num_splits=self.num_splits,
                    deterministic=self.deterministic_backward,
                    has_softcap=False,
                    has_window=False,
                    api_source=self.api_source,
                    config_module=self._config_module,
                )
        selected_op = self._paged_decode_fwd if tile_mn is not None else self._paged_op
        assert selected_op is not None
        if tile_mn is not None:
            kwargs.pop("deterministic")  # backward-only public API option
            kwargs["tile_mn"] = tile_mn
        forwards_out = out is not None and _accepts_keyword(selected_op, "out")
        return _PagedCall(
            key=key,
            op=selected_op,
            kwargs=kwargs,
            forwards_out=forwards_out,
            provenance=MappingProxyType(
                {
                    "strict_core_id": self.core_id,
                    "strict_schedule": self.strict_schedule,
                    "attention_backend": f"{self.backend_id}.paged",
                    "fa_api_source": self.api_source,
                    "fa_package_version": self.package_version,
                    "num_splits": self.num_splits,
                    "deterministic_backward": self.deterministic_backward,
                    "dropout_p": 0.0,
                    "split_kv": self.split_kv.resolve(
                        max_seqlen_k, backend=self.backend_id
                    ).to_dict(),
                    "merge_order": self.merge_order,
                    "accum_dtype": self.accum_dtype,
                    "downcast_at": self.downcast_at,
                    "kv_layout": "paged_direct",
                    "query_tile_m": tile_mn[0] if tile_mn is not None else "library_default",
                    "paged_tile_mn": list(tile_mn) if tile_mn is not None else "library_default",
                    "output_buffer_reused": forwards_out,
                    "fallback": False,
                    "fallback_reason": None,
                    "native_attention_arithmetic": True,
                    "production_ready": True,
                    "reference_only": False,
                }
            ),
        )

    @staticmethod
    def _validate_paged_result(q: torch.Tensor, out_fa: Any, lse: Any) -> None:
        expected_lse_shape = (q.size(0), q.size(2), q.size(1))
        if not isinstance(out_fa, torch.Tensor) or tuple(out_fa.shape) != tuple(q.shape):
            raise StrictFlashAttentionUnavailable(
                f"paged FlashAttention output must have shape {tuple(q.shape)}"
            )
        if not isinstance(lse, torch.Tensor) or tuple(lse.shape) != expected_lse_shape:
            raise StrictFlashAttentionUnavailable(
                f"paged FlashAttention LSE must have shape {expected_lse_shape}"
            )
        if out_fa.dtype != q.dtype or lse.dtype != torch.float32:
            raise StrictFlashAttentionUnavailable(
                "paged FlashAttention returned an incompatible output dtype"
            )
        if out_fa.device != q.device or lse.device != q.device:
            raise StrictFlashAttentionUnavailable(
                "paged FlashAttention returned output on an incompatible device"
            )

    @staticmethod
    def _validate_paged_bshd_inputs(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        page_table: torch.Tensor,
        seqused_k: torch.Tensor,
        max_seqlen_k: int,
    ) -> None:
        if q.ndim != 4 or q.size(1) != 1:
            raise ValueError("paged q must use [B, 1, H, D]")
        if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
            raise ValueError("paged k/v must use [pages, page_size, H, D]")
        if q.size(2) % k_cache.size(2) != 0 or q.size(3) != k_cache.size(3):
            raise ValueError("paged q/k head counts or head dimensions are incompatible")
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("strict paged Attention supports FP16/BF16 only")
        if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
            raise ValueError("paged q/k/v must share one dtype")
        if not (q.is_cuda and k_cache.is_cuda and v_cache.is_cuda):
            raise ValueError("strict paged Attention requires CUDA tensors")
        if not (q.device == k_cache.device == v_cache.device):
            raise ValueError("paged q/k/v must be on one CUDA device")
        if page_table.shape[0] != q.size(0) or page_table.dtype != torch.int32:
            raise ValueError("page_table must be int32 with one row per query")
        if seqused_k.shape != (q.size(0),) or seqused_k.dtype != torch.int32:
            raise ValueError("seqused_k must be int32 with one length per query")
        if page_table.device != q.device or seqused_k.device != q.device:
            raise ValueError("paged Attention metadata must be on the Q device")
        if max_seqlen_k <= 0 or max_seqlen_k > page_table.size(1) * k_cache.size(1):
            raise ValueError("max_seqlen_k exceeds the page table capacity")

    @staticmethod
    def _validate_bshd_inputs(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
    ) -> None:
        if key_padding_mask is not None:
            raise ValueError(
                "strict FA4 core does not accept padding masks; materialize each logical row"
            )
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("q/k/v must be 4-D [B, S, H, D]")
        if q.size(0) < 1:
            raise ValueError("strict FA4 core requires at least one logical batch row")
        if k.size(0) != q.size(0) or v.size(0) != q.size(0):
            raise ValueError("q/k/v batch sizes must match")
        if k.shape != v.shape or q.size(3) != k.size(3):
            raise ValueError("k/v shapes and q/k/v head dimensions must match")
        if q.size(2) % k.size(2) != 0:
            raise ValueError("Q heads must be divisible by KV heads for GQA")
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("strict FA4 core supports FP16/BF16 only")
        if k.dtype != q.dtype or v.dtype != q.dtype:
            raise ValueError("q/k/v must share one dtype")
        if not (q.is_cuda and k.is_cuda and v.is_cuda):
            raise ValueError("strict FA4 core requires CUDA tensors")
        if not (q.device == k.device == v.device):
            raise ValueError("q/k/v must be on one CUDA device")

    @staticmethod
    def _validate_inputs(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
    ) -> None:
        if key_padding_mask is not None:
            raise ValueError(
                "strict FA4 core does not accept padding masks; materialize each logical row"
            )
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("q/k/v must be 4-D [B, H, S, D]")
        if q.size(0) < 1:
            raise ValueError("strict FA4 core requires at least one logical batch row")
        if k.size(0) != q.size(0) or v.size(0) != q.size(0):
            raise ValueError("q/k/v batch sizes must match")
        if k.shape != v.shape or q.size(3) != k.size(3):
            raise ValueError("k/v shapes and q/k/v head dimensions must match")
        if q.size(1) % k.size(1) != 0:
            raise ValueError("Q heads must be divisible by KV heads for GQA")
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("strict FA4 core supports FP16/BF16 only")
        if k.dtype != q.dtype or v.dtype != q.dtype:
            raise ValueError("q/k/v must share one dtype")
        if not (q.is_cuda and k.is_cuda and v.is_cuda):
            raise ValueError("strict FA4 core requires CUDA tensors")
        if not (q.device == k.device == v.device):
            raise ValueError("q/k/v must be on one CUDA device")


class FlashAttentionOp:
    """
    Standard FlashAttention wrapper for CUDA.
    Demonstrates the reference structure for adding new operator families.
    """

    def __init__(self):
        if not _EXT_AVAILABLE:
            raise RuntimeError(
                "Core binary extension is unavailable. FlashAttention cannot be initialized."
            )

        try:
            from flash_attn import flash_attn_func

            self.op = flash_attn_func
            logger.info("Successfully linked to external flash_attn library.")
        except ImportError:
            if hasattr(_C, "flash_attn_forward"):
                self.op = _C.flash_attn_forward
                logger.info("Successfully linked to RL-Kernel _C.flash_attn_forward.")
            else:
                raise RuntimeError(
                    "Neither external flash_attn nor _C.flash_attn_forward is available."
                ) from None

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dropout_p: float = 0.0,
        softmax_scale: float | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """
        Standard attention forward pass.
        Args:
            q: (batch, seqlen, nheads, headdim)
            k: (batch, seqlen, nheads_k, headdim)
            v: (batch, seqlen, nheads_k, headdim)
        """
        assert q.dtype in [
            torch.float16,
            torch.bfloat16,
        ], "FlashAttention requires FP16 or BF16"
        assert q.is_cuda and k.is_cuda and v.is_cuda, "Inputs must be on CUDA device"

        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()

        return self.op(q, k, v, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
