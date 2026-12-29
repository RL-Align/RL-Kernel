# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
from itertools import accumulate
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

# Standalone FA4 4.0.0b45 can switch tiles for short sequences at width 128.
# Keep the same path when a longer sequence joins the batch.
_PACKED_LENGTH_FLOOR = 257
_FA4_API_SOURCE = "flash_attn.cute.interface"
_FA4_COMPAT_API_SOURCE = "vllm.vllm_flash_attn.cute.interface"
_FA4_API_SOURCES = (_FA4_API_SOURCE, _FA4_COMPAT_API_SOURCE)
_FA4_REQUIRED_PARAMETERS = frozenset(
    {"softmax_scale", "causal", "num_splits", "pack_gqa", "deterministic", "return_lse"}
)
_FA4_PAGED_REQUIRED_PARAMETERS = _FA4_REQUIRED_PARAMETERS | frozenset(
    {"page_table", "seqused_k", "max_seqlen_k"}
)


def packed_kernel_id(result: DeterministicAttentionCoreResult) -> str:
    """Identify the actual varlen implementation and arithmetic controls for readback."""
    info = result.provenance
    return (
        f"{info['fa_api_source']}.{info['fa_function']}@{info['fa_package_version']}"
        f"/{info['strict_schedule']}/causal={info['causal']}"
        f"/num_splits={info['num_splits']}/deterministic={info['deterministic_backward']}"
        f"/length_floor={info['length_floor']}"
        f"/bwd_head_fold={info['bwd_head_fold']}"
        f"/pack_gqa={info['pack_gqa']}/scale={info['softmax_scale']}/dropout={info['dropout_p']}"
    )


class StrictFlashAttentionUnavailable(RuntimeError):
    """Raised when the exact FlashAttention production contract is unavailable."""


def _load_fa4_cute_op() -> tuple[Callable[..., Any], str, str]:
    errors: list[str] = []
    for api_source in _FA4_API_SOURCES:
        try:
            module = importlib.import_module(api_source)
            op = module.flash_attn_func
        except (AttributeError, ImportError, OSError, RuntimeError) as exc:
            errors.append(f"{api_source}: {exc}")
            continue

        packages = (
            ("vllm",) if api_source == _FA4_COMPAT_API_SOURCE else ("flash-attn-4", "flash-attn")
        )
        package_version = "unknown"
        for name in packages:
            try:
                package_version = importlib.metadata.version(name)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        return op, package_version, api_source

    raise StrictFlashAttentionUnavailable(
        "strict CUDA Attention requires a FlashAttention CuTe API; tried "
        + ", ".join(_FA4_API_SOURCES)
        + (f" ({'; '.join(errors)})" if errors else "")
    )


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
    ) -> None:
        requested = SplitKVSpec.disabled() if split_kv is None else split_kv
        if not isinstance(requested, SplitKVSpec):
            raise TypeError("split_kv must be a SplitKVSpec")
        if requested.mode is not SplitKVMode.DISABLED:
            raise ValueError("strict FA4 Attention requires Split-KV to be disabled")
        if _op is None:
            op, package_version, api_source = _load_fa4_cute_op()
            paged_op = getattr(importlib.import_module(api_source), "flash_attn_varlen_func", None)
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
        self._paged_decode_fwd: Callable[..., Any] | None = None
        if _op is None:
            # Only the query tile changes. Keep the 128-key softmax blocks,
            # no-split-KV order, GQA packing and FP32 accumulation intact.
            fwd = getattr(importlib.import_module(api_source), "_flash_attn_fwd", None)
            if callable(fwd) and "tile_mn" in inspect.signature(fwd).parameters:
                self._paged_decode_fwd = fwd
        self._packed_offsets: dict[tuple[Any, ...], torch.Tensor] = {}
        self._validated_position_layouts: dict[tuple[Any, ...], None] = {}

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
        return self._checked_result(result, q, (q.size(0), q.size(2), q.size(1)), k.size(1))

    @staticmethod
    def _packed_backward_fold(api_source: str) -> str:
        # Some CuTe releases choose a different dK/dV reduction for a long
        # sequence packed with short ones. The forward pack_gqa flag does not
        # control this. Read the backend's cached setting, never change it here.
        api = importlib.import_module(api_source)
        getter = getattr(getattr(api, "utils", None), "_get_bwd_pack_gqa_override", None)
        if getter is None:
            return "backend"
        if getter() != 0:
            raise StrictFlashAttentionUnavailable(
                "strict packed GQA needs FLASH_ATTENTION_BWD_PACK_GQA=0 before process start"
            )
        return "off"

    def forward_packed_with_lse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        q_lengths: tuple[int, ...],
        kv_lengths: tuple[int, ...],
        causal: bool,
        scale: float | None = None,
    ) -> DeterministicAttentionCoreResult:
        """Attend within paired THD segments, including a single segment. LSE is [H, Tq].

        Lengths are positive host integers. Causal attention is aligned self-attention.
        For CuTe versions with adaptive backward head folding, launch the process
        with FLASH_ATTENTION_BWD_PACK_GQA=0 for GQA. The forward pack_gqa flag
        stays enabled for unequal head counts.
        """
        if q.ndim == 3 and q.size(-1) != 128:
            raise ValueError("strict packed FA4 requires head width 128")
        if not q_lengths or len(q_lengths) != len(kv_lengths):
            raise ValueError("expected matching nonempty segment counts")
        for t, lengths in ((q, q_lengths), (k, kv_lengths), (v, kv_lengths)):
            if t.ndim != 3 or min(t.shape[1:]) < 1:
                raise ValueError("packed inputs must have shape [tokens, heads, width]")
            if (
                any(type(n) is not int or n <= 0 for n in lengths)
                or sum(lengths) != t.size(0)
                or t.size(0) >= 2**31
            ):
                raise ValueError("positive segment lengths must cover the tensor and fit int32")
        if causal and q_lengths != kv_lengths:
            raise ValueError("packed causal attention requires aligned self-attention segments")
        self._validate_bshd_inputs(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), None)
        if self._paged_op is None:
            raise StrictFlashAttentionUnavailable(
                "packed attention requires flash_attn_varlen_func"
            )

        # Reuse the same boundaries across layers and denoising steps. Keep the
        # allocation on its producer stream, including when that stream evicts it.
        stream = torch.cuda.current_stream(q.device).cuda_stream

        def offsets(lengths: tuple[int, ...]) -> torch.Tensor:
            key = (q.device, stream, tuple(lengths))
            cached = self._packed_offsets.get(key)
            if cached is not None:
                return cached
            # A rollout may populate this cache before autograd saves the offsets.
            with torch.inference_mode(False):
                cu = torch.tensor(
                    list(accumulate(lengths, initial=0)), dtype=torch.int32, device=q.device
                )
            if len(self._packed_offsets) >= 32:
                self._packed_offsets.clear()
            self._packed_offsets[key] = cu
            return cu

        cu_q = offsets(q_lengths)
        pack_gqa = q.size(1) > k.size(1)
        fold = self._packed_backward_fold(self.api_source) if pack_gqa else "n/a"
        result = self._paged_op(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_q if q_lengths == kv_lengths else offsets(kv_lengths),
            max_seqlen_q=max(_PACKED_LENGTH_FLOOR, max(q_lengths)),
            max_seqlen_k=max(_PACKED_LENGTH_FLOOR, max(kv_lengths)),
            softmax_scale=scale,
            causal=causal,
            num_splits=self.num_splits,
            pack_gqa=pack_gqa,
            deterministic=self.deterministic_backward,
            return_lse=True,
        )
        return self._checked_result(
            result,
            q,
            (q.size(1), q.size(0)),
            max(kv_lengths),
            fa_function="flash_attn_varlen_func",
            layout="THD",
            length_floor=_PACKED_LENGTH_FLOOR,
            bwd_head_fold=fold,
            pack_gqa=pack_gqa,
            softmax_scale="default" if scale is None else scale,
            causal=causal,
            q_lengths=q_lengths,
            kv_lengths=kv_lengths,
        )

    def _checked_result(
        self,
        result: Any,
        q: torch.Tensor,
        expected_lse_shape: tuple[int, ...],
        k_length: int,
        **extra: Any,
    ) -> DeterministicAttentionCoreResult:
        if not isinstance(result, tuple) or len(result) != 2:
            raise StrictFlashAttentionUnavailable(
                "FlashAttention CuTe must return exactly (out, lse) when return_lse=True"
            )
        out_fa, lse = result
        if not isinstance(out_fa, torch.Tensor) or not isinstance(lse, torch.Tensor):
            raise StrictFlashAttentionUnavailable("FlashAttention CuTe returned non-tensor output")
        expected_out_shape = q.shape
        if tuple(out_fa.shape) != expected_out_shape:
            raise StrictFlashAttentionUnavailable(
                f"FlashAttention output must have shape {tuple(expected_out_shape)}"
            )
        if tuple(lse.shape) != expected_lse_shape:
            raise StrictFlashAttentionUnavailable(
                f"FlashAttention LSE must have shape {expected_lse_shape}"
            )
        if out_fa.dtype != q.dtype:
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
                **extra,
                "strict_core_id": self.core_id,
                "strict_schedule": self.strict_schedule,
                "attention_backend": self.backend_id,
                "fa_api_source": self.api_source,
                "fa_package_version": self.package_version,
                "num_splits": self.num_splits,
                "deterministic_backward": self.deterministic_backward,
                "dropout_p": 0.0,
                "split_kv": self.split_kv.resolve(k_length, backend=self.backend_id).to_dict(),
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

    def forward_causal_paged_bshd_with_lse(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        page_table: torch.Tensor,
        seqused_k: torch.Tensor,
        max_seqlen_k: int,
        causal: bool,
        query_position_ids: torch.Tensor,
        key_position_ids: torch.Tensor,
        scale: float | None = None,
    ) -> DeterministicAttentionCoreResult:
        """Decode one trailing query per request directly from a paged cache.

        Position IDs are logical [B, 1] and [B, max_seqlen_k]. Only the live
        prefix of each key row is used. During graph replay invalid metadata
        triggers a device assertion, so validate requests before replay.
        """
        if causal is not True:
            raise ValueError("causal paged decode requires causal=True")
        if self._paged_op is None:
            raise StrictFlashAttentionUnavailable(
                "causal paged decode requires flash_attn_varlen_func"
            )
        if any(x.requires_grad for x in (q, k_cache, v_cache)):
            raise ValueError("causal paged decode is inference only")
        if q.ndim != 4 or min(q.shape) < 1 or q.size(-1) != 128:
            raise ValueError("causal paged decode requires nonempty BSHD queries of width 128")
        if page_table.ndim != 2 or k_cache.ndim != 4 or min(k_cache.shape) < 1:
            raise ValueError("expected a 2D page table and nonempty 4D cache")
        self._validate_paged_bshd_inputs(
            q,
            k_cache,
            v_cache,
            page_table=page_table,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
        )
        self._validate_paged_positions(
            query_position_ids,
            key_position_ids,
            seqused_k,
            max_seqlen_k,
            page_table,
            k_cache.size(0),
            k_cache.size(1),
        )
        pack_gqa = q.size(2) > k_cache.size(2)
        result = self._paged_op(
            q,
            k_cache,
            v_cache,
            page_table=page_table,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=scale,
            causal=True,
            num_splits=self.num_splits,
            pack_gqa=pack_gqa,
            deterministic=self.deterministic_backward,
            return_lse=True,
        )
        return self._checked_result(
            result,
            q,
            (q.size(0), q.size(2), 1),
            max_seqlen_k,
            fa_function="flash_attn_varlen_func",
            kv_layout="paged_direct",
            causal=True,
            pack_gqa=pack_gqa,
        )

    @staticmethod
    def _validate_paged_positions(
        query: torch.Tensor | None,
        keys: torch.Tensor | None,
        lengths: torch.Tensor,
        capacity: int,
        table: torch.Tensor,
        pages: int,
        page_size: int,
    ) -> None:
        """FA4 aligns a single query with the last live key, ignoring right padding."""
        batch = lengths.size(0)
        if query is None or keys is None:
            raise ValueError(
                "causal paged attention requires query_position_ids and key_position_ids"
            )
        if query.shape != (batch, 1) or keys.shape != (batch, capacity):
            raise ValueError("expected position IDs of shape [B, 1] and [B, max_seqlen_k]")
        for ids in (query, keys):
            if ids.device != lengths.device or ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("position IDs must be integers on the Q device")

        # Validate logical positions before dispatch. Physical page order is unrelated.
        offsets = torch.arange(capacity, device=lengths.device)
        live = offsets < lengths[:, None]
        valid = (lengths > 0) & (lengths <= capacity)
        valid &= query[:, 0] == keys[:, 0].long() + lengths - 1
        valid &= ((keys == keys[:, :1] + offsets) | ~live).all(dim=1)
        used = torch.arange(table.size(1), device=lengths.device) * page_size < lengths[:, None]
        valid &= (((table >= 0) & (table < pages)) | ~used).all(dim=1)
        message = "invalid causal cache lengths, positions or page indices"
        # Replay must validate the current metadata without a host read.
        if lengths.is_cuda and torch.cuda.is_current_stream_capturing():
            torch._assert_async(valid.all(), message)
        elif not bool(valid.all()):
            raise ValueError(message)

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

        paged_kwargs = {
            "page_table": page_table,
            "seqused_k": seqused_k,
            "max_seqlen_k": max_seqlen_k,
            "softmax_scale": scale,
            "causal": False,
            "num_splits": self.num_splits,
            "pack_gqa": q.size(2) > k_cache.size(2),
            "deterministic": self.deterministic_backward,
            "return_lse": True,
        }
        if out is not None:
            paged_kwargs["out"] = out
        small_query_tile = (
            self._paged_decode_fwd is not None
            and q.size(1) == 1
            and q.size(-1) == v_cache.size(-1) == 128
            and q.dtype == torch.bfloat16
            and q.size(2) == 4 * k_cache.size(2)
            and not q.requires_grad
            and not k_cache.requires_grad
            and not v_cache.requires_grad
            and torch.cuda.get_device_capability(q.device)[0] == 9
        )
        if small_query_tile:
            assert self._paged_decode_fwd is not None
            forward_kwargs = dict(paged_kwargs)
            forward_kwargs.pop("deterministic")  # backward-only public API option
            out_fa, lse, *_ = self._paged_decode_fwd(
                q, k_cache, v_cache, tile_mn=(64, 128), **forward_kwargs
            )
        else:
            out_fa, lse = self._paged_op(q, k_cache, v_cache, **paged_kwargs)
        expected_lse_shape = (q.size(0), q.size(2), q.size(1))
        if not isinstance(out_fa, torch.Tensor) or tuple(out_fa.shape) != tuple(q.shape):
            raise StrictFlashAttentionUnavailable(
                f"paged FlashAttention output must have shape {tuple(q.shape)}"
            )
        if not isinstance(lse, torch.Tensor) or tuple(lse.shape) != expected_lse_shape:
            raise StrictFlashAttentionUnavailable(
                f"paged FlashAttention LSE must have shape {expected_lse_shape}"
            )
        if out_fa.dtype != resolved_dtype or lse.dtype != torch.float32:
            raise StrictFlashAttentionUnavailable(
                "paged FlashAttention returned an incompatible output dtype"
            )
        if out is not None and out_fa.data_ptr() != out.data_ptr():
            raise StrictFlashAttentionUnavailable(
                "paged FlashAttention did not write to the requested output buffer"
            )
        return DeterministicAttentionCoreResult(
            out=out_fa,
            lse=lse.contiguous(),
            provenance={
                "strict_core_id": self.core_id,
                "strict_schedule": self.strict_schedule,
                "attention_backend": f"{self.backend_id}.paged",
                "fa_api_source": self.api_source,
                "fa_package_version": self.package_version,
                "num_splits": self.num_splits,
                "deterministic_backward": self.deterministic_backward,
                "dropout_p": 0.0,
                "split_kv": self.split_kv.resolve(max_seqlen_k, backend=self.backend_id).to_dict(),
                "merge_order": self.merge_order,
                "accum_dtype": self.accum_dtype,
                "downcast_at": self.downcast_at,
                "kv_layout": "paged_direct",
                "query_tile_m": 64 if small_query_tile else "library_default",
                "output_buffer_reused": out is not None,
                "fallback": False,
                "fallback_reason": None,
                "native_attention_arithmetic": True,
                "production_ready": True,
                "reference_only": False,
            },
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
