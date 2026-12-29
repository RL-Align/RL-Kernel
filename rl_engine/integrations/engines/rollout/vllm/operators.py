# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tensor-layout adapters from framework boundaries to semantic operators.

This module owns no numerical kernel selection. Attention and FFN instances
are resolved by :class:`OperatorBridge`; Logp uses the existing contract-aware
``KernelRegistry`` dispatch shared with the Vime provider.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import torch

from rl_engine.contracts.operators.attention import AttentionMode, AttentionRole
from rl_engine.contracts.operators.logprob import (
    LogprobContract,
    LogprobDType,
    LogprobRole,
    MaskSpec,
)
from rl_engine.contracts.operators.logprob import ReductionSpec as LogprobReductionSpec
from rl_engine.contracts.operators.logprob import ShardingSpec as LogprobShardingSpec
from rl_engine.integrations.common.linear_logp import (
    LinearLogpWrapper,
    take_rollout_linear_logp_context,
)
from rl_engine.integrations.common.operators import (
    ATTENTION_BACKEND_ID,
    FFN_BACKEND_ID,
    SemanticOperatorHandle,
    _compact_attention_provenance,
    _dense_attention_contract,
    _device_name,
    _dtype_name,
    _npu_available,
    _require_attention_accelerator,
    _require_ffn_accelerator,
    _require_logp_accelerator,
    _require_nvidia_cuda,
    _split_gate_up,
    _strict_attention_projection_provenance,
    _tensor_cache_token,
    _weight,
)
from rl_engine.integrations.common.readiness import deterministic_projection_verified
from rl_engine.integrations.common.runtime import (
    FrameworkOperatorIntegration,
    UnsupportedGroupPath,
    agree_group_preflight,
    resolve_group_preflight,
)
from rl_engine.ops.gemm.det_gemm import det_gemm_backend_id
from rl_engine.reference.logprob.vocab_parallel_logp import BACKEND_ID as LOGP_BACKEND_ID
from rl_engine.reference.logprob.vocab_parallel_logp import DEFAULT_NUM_VOCAB_TILES
from rl_engine.runtime.groups import OperatorGroup
from rl_engine.runtime.provenance.dispatch import SettledProvenance


def _optional_env_int(name: str) -> int | None:
    value = os.getenv(name, "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _tensor_metadata(tensor: torch.Tensor) -> dict[str, Any]:
    """Describe a hot-path tensor without reading CUDA values on the host."""

    return {
        "shape": list(tensor.shape),
        "dtype": _dtype_name(tensor),
        "device": str(tensor.device),
        "numel": int(tensor.numel()),
    }


def _tensor_debug_stats(tensor: torch.Tensor) -> dict[str, Any]:
    detached = tensor.detach()
    stats = _tensor_metadata(detached)
    if detached.numel() == 0:
        return stats
    values = detached.float()
    stats.update(
        {
            "min": float(values.min().item()),
            "max": float(values.max().item()),
            "mean": float(values.mean().item()),
        }
    )
    return stats


def _diff_debug_stats(left: torch.Tensor, right: torch.Tensor) -> dict[str, Any]:
    if left.shape != right.shape:
        return {
            "shape_mismatch": True,
            "left_shape": list(left.shape),
            "right_shape": list(right.shape),
        }
    diff = (left.detach().float() - right.detach().float()).abs()
    stats = _tensor_debug_stats(diff)
    stats["mismatch_count"] = int(torch.ne(left.detach(), right.detach()).sum().item())
    return stats


@lru_cache(maxsize=1)
def _rocm_paged_kv_max_tokens() -> int | None:
    """Return an optional workload bound for AITER paged scheduling."""

    value = os.environ.get("RL_KERNEL_ROCM_PAGED_KV_MAX_TOKENS", "").strip()
    if not value:
        return None
    try:
        limit = int(value)
    except ValueError as exc:
        raise RuntimeError("RL_KERNEL_ROCM_PAGED_KV_MAX_TOKENS must be an integer") from exc
    if limit <= 0:
        raise RuntimeError("RL_KERNEL_ROCM_PAGED_KV_MAX_TOKENS must be positive")
    return limit


def _vllm_tp_coordinator() -> Any:
    try:
        from vllm.distributed.parallel_state import get_tp_group

        return get_tp_group()
    except (ImportError, AssertionError, RuntimeError):
        return None


def _vllm_tp_coordinates() -> tuple[int, int, Any]:
    coordinator = _vllm_tp_coordinator()
    group = getattr(coordinator, "device_group", coordinator)
    rank = int(getattr(coordinator, "rank_in_group", 0))
    world = int(getattr(coordinator, "world_size", 1))
    return world, rank, group


def _vllm_cp_world() -> int:
    from vllm.distributed import get_dcp_group, get_pcp_group

    return int(get_pcp_group().world_size) * int(get_dcp_group().world_size)


def _vllm_kv_cache_views(
    kv_cache: torch.Tensor,
    *,
    head_size: int,
    num_kv_heads: int | None = None,
    platform: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CUDA and ROCm vLLM caches as [blocks, block, kv_heads, head]."""

    def normalize(plane: torch.Tensor) -> torch.Tensor:
        if plane.ndim != 4 or plane.size(-1) != head_size:
            raise RuntimeError("vLLM K/V cache planes must be 4-D with a head-size tail")
        if num_kv_heads is None or plane.size(2) == num_kv_heads:
            # [blocks, block, heads, head] (LBHNC after selecting K/V).
            return plane
        if plane.size(1) == num_kv_heads:
            # [blocks, heads, block, head].
            return plane.permute(0, 2, 1, 3)
        if plane.size(0) == num_kv_heads:
            # [heads, blocks, block, head] (LHBNC after selecting K/V).
            return plane.permute(1, 2, 0, 3)
        raise RuntimeError("vLLM K/V cache layout does not expose the declared number of KV heads")

    # RL-Kernel's ROCm backend allocates token-major pages so AITER CK can read
    # the paged cache directly.  Splitting the packed tail is then a zero-copy
    # [blocks, block, heads, head] view with page-major strides.  Native AITER
    # keeps the head dimension before the block dimension and still needs the
    # transpose below.
    if kv_cache.ndim == 4 and kv_cache.size(-1) == 2 * head_size:
        if (
            platform == "rocm"
            and num_kv_heads is not None
            and kv_cache.size(2) == num_kv_heads
            and kv_cache.size(1) != num_kv_heads
        ):
            return kv_cache.split(head_size, dim=-1)
        return kv_cache.transpose(1, 2).split(head_size, dim=-1)
    if (
        kv_cache.ndim == 4
        and platform == "rocm"
        and kv_cache.size(1) == 2
        and num_kv_heads is not None
        and kv_cache.size(-1) == num_kv_heads * head_size
    ):
        key_cache, value_cache = kv_cache.unbind(1)
        blocks, block_size, _packed_heads = key_cache.shape
        return (
            key_cache.view(blocks, block_size, num_kv_heads, head_size),
            value_cache.view(blocks, block_size, num_kv_heads, head_size),
        )
    # The K/V axis is leading in CUDA FlashAttention caches and follows the
    # block axis in the ROCm AITER layouts.  Prefer the platform convention in
    # the ambiguous two-block case where both dimensions happen to equal two.
    if kv_cache.ndim == 5 and platform == "rocm" and kv_cache.size(1) == 2:
        key_cache, value_cache = kv_cache.unbind(1)
        return normalize(key_cache), normalize(value_cache)
    if kv_cache.ndim == 5 and kv_cache.size(0) == 2:
        key_cache, value_cache = kv_cache.unbind(0)
        return normalize(key_cache), normalize(value_cache)
    if kv_cache.ndim == 5 and kv_cache.size(1) == 2:
        key_cache, value_cache = kv_cache.unbind(1)
        return normalize(key_cache), normalize(value_cache)
    if (
        kv_cache.ndim == 4
        and kv_cache.size(1) == 2
        and num_kv_heads is not None
        and kv_cache.size(-1) == num_kv_heads * head_size
    ):
        key_cache, value_cache = kv_cache.unbind(1)
        blocks, block_size, _packed_heads = key_cache.shape
        return (
            key_cache.view(blocks, block_size, num_kv_heads, head_size),
            value_cache.view(blocks, block_size, num_kv_heads, head_size),
        )
    raise RuntimeError("vLLM Attention KV cache does not match a supported CUDA/ROCm paged layout")


class VllmAttentionOperator:
    """Materialize logical rows from vLLM paged KV, then call the wrapper."""

    backend_id = ATTENTION_BACKEND_ID

    def __init__(
        self,
        handle: SemanticOperatorHandle | None = None,
        *,
        projection_collective_backend: Callable[[], str | None] | None = None,
        projection_stats: Callable[[], Mapping[str, Any]] | None = None,
    ) -> None:
        self._handle = handle or SemanticOperatorHandle(
            target="rollout", semantic_op="attention", backend_id=self.backend_id
        )
        self._projection_collective_backend = projection_collective_backend
        self._projection_stats = projection_stats
        self._last_phase: str | None = None
        self._tp_coordinates: tuple[int, int, Any] | None = None
        self._metadata_cache_key: tuple[Any, ...] | None = None
        self._metadata_cache_owners: set[int] = set()
        self._metadata_cache_value: tuple[list[dict[str, Any]], dict[str, Any]] | None = None
        self._dense_prefill_layout_key: tuple[Any, ...] | None = None
        self._dense_prefill_layout_value: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self._dense_prefill_position_ids: dict[tuple[Any, ...], torch.Tensor] = {}
        self._rocm_decode_warmup_key: tuple[Any, ...] | None = None
        self._rocm_paged_metadata_key: tuple[Any, ...] | None = None
        self._rocm_paged_metadata_owners: set[int] = set()
        self._rocm_paged_metadata_value: dict[str, Any] | None = None
        self._rocm_kv_indptr_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._phase_provenance: dict[str, dict[str, Any]] = {}
        self._phase_keys: dict[str, tuple[Any, ...] | None] = {}
        self._settled: tuple[dict[str, Any], bool | None, SettledProvenance] | None = None
        self._pcp: Any | None = None

    def bind_inference(self) -> None:
        """Resolve the backend after vLLM has selected the worker CUDA device."""

        if self._tp_coordinates is not None:
            return
        tp_world, tp_rank, tp_group = _vllm_tp_coordinates()
        device = torch.device("cuda", torch.cuda.current_device())
        self._handle.get(
            torch.empty((1,), device=device, dtype=torch.bfloat16),
            topology={
                "world_size": tp_world,
                "tensor_parallel_size": tp_world,
                "context_parallel_size": 1,
            },
        )
        self._tp_coordinates = (tp_world, tp_rank, tp_group)

    def warmup_rocm_decode(self, impl: Any, *, dtype: torch.dtype) -> None:
        """Warm the exact strict decode schedule before rollout timing."""

        if torch.version.hip is None or dtype not in (torch.float16, torch.bfloat16):
            return
        device = torch.device("cuda", torch.cuda.current_device())
        key = (
            device.index,
            dtype,
            int(impl.num_heads),
            int(impl.num_kv_heads),
            int(impl.head_size),
        )
        if self._rocm_decode_warmup_key == key:
            return
        if self._tp_coordinates is None:
            self.bind_inference()
        assert self._tp_coordinates is not None
        tp_world, _tp_rank, _tp_group = self._tp_coordinates
        bound = self._handle.get(
            torch.empty((1,), device=device, dtype=dtype),
            topology={
                "world_size": tp_world,
                "tensor_parallel_size": tp_world,
                "context_parallel_size": 1,
            },
        )
        runtime = bound.bind_accelerator_runtime(torch.empty((1,), device=device, dtype=dtype))
        page_size = 16
        core = getattr(runtime, "_core", None)
        if getattr(core, "attention_backend", "ck") == "triton":
            from rl_engine.backends.rocm.attention import chunked_flash_attn

            chunked_flash_attn.warmup(
                device,
                num_q_heads=int(impl.num_heads),
                num_kv_heads=int(impl.num_kv_heads),
                dtype=dtype,
            )
            from rl_engine.backends.rocm.gemm import mfma_gemm

            mfma_gemm.warmup(device)
        q = torch.empty(
            (1, int(impl.num_heads), 1, int(impl.head_size)),
            device=device,
            dtype=dtype,
        )
        cache_shape = (
            1,
            page_size,
            int(impl.num_kv_heads),
            int(impl.head_size),
        )
        k_cache = torch.empty(cache_shape, device=device, dtype=dtype)
        v_cache = torch.empty_like(k_cache)
        page_table = torch.zeros((1, 1), device=device, dtype=torch.int32)
        seqused_k = torch.full((1,), page_size, device=device, dtype=torch.int32)
        cu_seqlens_q = torch.tensor((0, 1), device=device, dtype=torch.int32)
        kv_indptr = torch.tensor((0, 1), device=device, dtype=torch.int32)
        out = torch.empty_like(q)
        with torch.inference_mode():
            runtime.forward_paged_with_lse(
                q,
                k_cache,
                v_cache,
                page_table=page_table,
                seqused_k=seqused_k,
                max_seqlen_k=page_size,
                scale=float(impl.scale),
                out=out,
                return_lse=False,
                page_table_validated=True,
                cu_seqlens_q=cu_seqlens_q,
                kv_indptr=kv_indptr,
            )
            dense_q = torch.empty(
                (1, int(impl.num_heads), page_size, int(impl.head_size)),
                device=device,
                dtype=dtype,
            )
            dense_k = k_cache.permute(0, 2, 1, 3).contiguous()
            dense_v = v_cache.permute(0, 2, 1, 3).contiguous()
            positions = torch.arange(page_size, device=device, dtype=torch.int64).unsqueeze(0)
            runtime._core.forward_with_lse(
                dense_q,
                dense_k,
                dense_v,
                causal=True,
                scale=float(impl.scale),
                query_position_ids=positions,
                key_position_ids=positions,
            )
        torch.cuda.synchronize(device)
        self._rocm_decode_warmup_key = key

    def _deterministic_projection_provenance(self, runtime_platform: str) -> dict[str, Any]:
        # Standalone instances created without vllm/runtime wiring omit projection counters
        # and therefore report zeroes so strict readiness fails closed if checked directly.
        stats = (
            dict(self._projection_stats())
            if self._projection_stats is not None
            else {
                "bound_projections": {"qkv": 0, "o_proj": 0},
                "executed_projections": {"qkv": 0, "o_proj": 0},
            }
        )
        return {
            **_strict_attention_projection_provenance(runtime_platform),
            **stats,
        }

    def live_provenance(self, provenance: Mapping[str, Any]) -> dict[str, Any]:
        """Refresh ``deterministic_projection`` counters from live projection execution."""

        updated = dict(provenance)
        execution = updated.get("execution")
        if self._projection_stats is not None and isinstance(execution, Mapping):
            det_proj = execution.get("deterministic_projection")
            if isinstance(det_proj, Mapping):
                updated_execution = dict(execution)
                updated_execution["deterministic_projection"] = {
                    **dict(det_proj),
                    **dict(self._projection_stats()),
                }
                updated["execution"] = updated_execution
        return updated

    @property
    def provenance(self) -> Mapping[str, Any]:
        # Keep the phase and backend from the same call, even after a decode.
        phase = self._last_phase
        execution = self._phase_provenance[phase] if phase is not None else {}
        return self.live_provenance(
            {
                "interface": "vllm.attention.forward",
                "phase": phase,
                "operator": self.backend_id,
                "fallback": False,
                "semantic_instance": self._handle.provenance,
                "execution": {
                    **execution,
                    "captured_attention_phases": sorted(self._phase_provenance),
                },
            }
        )

    @property
    def settled_provenance(self) -> SettledProvenance | None:
        """Return ``provenance`` as one object that is kept while only its live counters move.

        A readback refreshes those counters through ``live_provenance``. Whether they verify the
        strict projections is evidence, so a change of that starts a new record.
        """

        phase = self._last_phase
        if phase is None:
            return None
        execution = self._phase_provenance[phase]
        verified = (
            None
            if self._projection_stats is None
            else deterministic_projection_verified(
                {"deterministic_projection": self._projection_stats()}
            )
        )
        if (
            self._settled is None
            or self._settled[0] is not execution
            or self._settled[1] != verified
        ):
            self._settled = (execution, verified, SettledProvenance(self.provenance))
        return self._settled[2]

    def _record_phase_provenance(
        self, phase: str, provenance: dict[str, Any], *, key: tuple[Any, ...] | None = None
    ) -> None:
        self._phase_provenance[phase] = provenance
        self._phase_keys[phase] = key
        self._last_phase = phase

    @staticmethod
    def _metadata_tensor(metadata: Any, *names: str) -> torch.Tensor:
        for name in names:
            value = getattr(metadata, name, None)
            if isinstance(value, torch.Tensor):
                return value
        raise RuntimeError(f"vLLM Attention metadata is missing {'/'.join(names)}")

    def _dense_prefill_layout(
        self,
        starts_cpu: torch.Tensor,
        lengths_cpu: torch.Tensor,
        *,
        num_prefills: int,
        num_actual: int,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Cache the host-only request layout across the decoder layers."""

        key = (
            _tensor_cache_token(starts_cpu),
            _tensor_cache_token(lengths_cpu),
            num_prefills,
            num_actual,
        )
        if self._dense_prefill_layout_key == key:
            if self._dense_prefill_layout_value is None:
                raise RuntimeError("dense prefill layout cache is empty")
            return self._dense_prefill_layout_value
        starts = tuple(int(v) for v in starts_cpu[: num_prefills + 1].tolist())
        lengths = tuple(int(v) for v in lengths_cpu[:num_prefills].tolist())
        value = (starts, lengths)
        self._dense_prefill_layout_key = key
        self._dense_prefill_layout_value = value
        return value

    def _dense_prefill_positions(
        self,
        length: int,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        key = (int(length), device.type, device.index)
        cached = self._dense_prefill_position_ids.get(key)
        if cached is not None:
            return cached
        if len(self._dense_prefill_position_ids) >= 128:
            self._dense_prefill_position_ids.pop(next(iter(self._dense_prefill_position_ids)))
        value = torch.arange(length, dtype=torch.int64, device=device).unsqueeze(0)
        self._dense_prefill_position_ids[key] = value
        return value

    def _rocm_dense_prefill(
        self,
        impl: Any,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
        attn_metadata: Any,
        runtime: Any,
        *,
        tp_rank: int,
        tp_world: int,
        num_actual: int,
    ) -> torch.Tensor | None:
        """Schedule pure prefill as dense per-request AITER launches.

        vLLM hands prefill Q/K/V in logical token order. Reusing those tensors
        avoids turning every token into a paged decode row (thousands of
        launches for one prompt) while keeping the strict runtime's one KV
        group reduction order identical to training.
        """

        if key is None or value is None:
            return None
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            return None
        if int(getattr(attn_metadata, "num_decodes", 0)) != 0:
            return None
        num_prefills = int(getattr(attn_metadata, "num_prefills", 0))
        if num_prefills <= 0 or int(getattr(attn_metadata, "num_extends", 0)) != 0:
            return None
        starts_cpu = getattr(attn_metadata, "_rlk_query_start_loc_cpu", None)
        lengths_cpu = getattr(attn_metadata, "_rlk_seq_lens_cpu", None)
        if not isinstance(starts_cpu, torch.Tensor) or starts_cpu.device.type != "cpu":
            return None
        if not isinstance(lengths_cpu, torch.Tensor) or lengths_cpu.device.type != "cpu":
            return None
        if starts_cpu.numel() < num_prefills + 1 or lengths_cpu.numel() < num_prefills:
            return None
        starts, lengths = self._dense_prefill_layout(
            starts_cpu,
            lengths_cpu,
            num_prefills=num_prefills,
            num_actual=num_actual,
        )
        if starts[0] != 0 or starts[-1] != num_actual:
            return None
        if any(
            end <= start or end - start != length
            for start, end, length in zip(starts[:-1], starts[1:], lengths, strict=True)
        ):
            return None

        output_heads = output.view(output.size(0), impl.num_heads, impl.head_size)
        for start, end in zip(starts[:-1], starts[1:], strict=True):
            query_row = query[start:end].permute(1, 0, 2).unsqueeze(0).contiguous()
            key_row = key[start:end].permute(1, 0, 2).unsqueeze(0).contiguous()
            value_row = value[start:end].permute(1, 0, 2).unsqueeze(0).contiguous()
            position_ids = self._dense_prefill_positions(
                end - start,
                device=query.device,
            )
            result = runtime.forward_with_lse(
                query_row,
                key_row,
                value_row,
                contract=_dense_attention_contract(
                    query_row,
                    key_row,
                    role=AttentionRole.INFER,
                    causal=True,
                    tp_rank=tp_rank,
                    tp_world_size=tp_world,
                    mode=AttentionMode.PREFILL,
                    global_sequence_length=end - start,
                ),
                causal=True,
                scale=float(impl.scale),
                cp_world_size=1,
                query_position_ids=position_ids,
                key_position_ids=position_ids,
                positions_are_sorted=True,
            )
            # vLLM uses a rank-3 output buffer at this boundary
            # ([tokens, heads, head_dim]); older integrations may provide the
            # equivalent flattened rank-2 view. Write through output_heads so
            # the adapter preserves the framework-owned layout in both cases.
            result_output = result.out.permute(0, 2, 1, 3).squeeze(0)
            output_group = output_heads.narrow(0, start, end - start)
            if result_output.shape != output_group.shape:
                raise RuntimeError(
                    "strict ROCm dense prefill output shape does not match vLLM: "
                    f"result={tuple(result_output.shape)}, "
                    f"output={tuple(output_group.shape)}"
                )
            output_group.copy_(result_output)
        if num_actual < output.size(0):
            output[num_actual:].zero_()
        self._record_phase_provenance(
            "prefill",
            {
                "framework_layout": "vllm_dense_qkv_prefill",
                "materialization": "direct_dense_qkv_to_aiter_ck",
                "tp_world_size": tp_world,
                "runtime_platform": "rocm",
                "triton_used": True,
                "prefill_request_count": num_prefills,
                "prefill_token_count": num_actual,
                "core_launch_count": num_prefills,
                "deterministic_projection": self._deterministic_projection_provenance("rocm"),
                "deterministic_all_reduce_backend": "unbound" if tp_world > 1 else "none",
                "direct_output_buffer": True,
            },
        )
        return output

    def _rocm_direct_paged_metadata(
        self,
        attn_metadata: Any,
        *,
        block_table: torch.Tensor,
        block_size: int,
        num_actual: int,
        cache_owner: Any,
        runtime_core: Any = None,
    ) -> tuple[dict[str, Any], bool] | None:
        """Prepare graph-safe paged metadata once and share it across layers."""

        num_decodes = int(getattr(attn_metadata, "num_decodes", 0))
        num_prefills = int(getattr(attn_metadata, "num_prefills", 0))
        num_extends = int(getattr(attn_metadata, "num_extends", 0))
        unified = bool(getattr(runtime_core, "supports_mixed_paged_batches", False))
        if unified:
            # The chunked Triton contract serves every request kind from one
            # causal launch, so mixed decode/extend/prefill batches need no
            # per-kind expansion.
            if num_decodes + num_extends + num_prefills <= 0 or num_actual <= 0:
                return None
            if num_extends or (num_decodes > 0 and num_prefills > 0):
                mode = "mixed"
            elif num_prefills > 0:
                mode = "prefill"
            else:
                mode = "decode"
            sequence_count = num_decodes + num_extends + num_prefills
            query_start_loc = self._metadata_tensor(attn_metadata, "query_start_loc")
            max_seqlen_q = int(getattr(attn_metadata, "max_query_len", 0) or 0)
            if max_seqlen_q <= 0:
                lengths = [
                    int(getattr(meta, "max_query_len", 0) or 0)
                    for meta in (
                        getattr(attn_metadata, "decode_metadata", None),
                        getattr(attn_metadata, "extend_metadata", None),
                        getattr(attn_metadata, "prefill_metadata", None),
                    )
                    if meta is not None
                ]
                max_seqlen_q = max(lengths) if lengths else 0
            causal = True
        elif num_extends or (num_decodes > 0) == (num_prefills > 0):
            return None
        else:
            mode = "prefill" if num_prefills > 0 else "decode"
            sequence_count = num_prefills if num_prefills > 0 else num_decodes
        if sequence_count <= 0 or num_actual <= 0:
            return None
        if unified:
            pass
        elif mode == "prefill":
            prefill = getattr(attn_metadata, "prefill_metadata", None)
            if prefill is None:
                return None
            query_start_loc = getattr(prefill, "query_start_loc", None)
            max_seqlen_q = int(getattr(prefill, "max_query_len", 0))
            causal = bool(getattr(attn_metadata, "causal", True))
        else:
            decode = getattr(attn_metadata, "decode_metadata", None)
            if decode is None:
                return None
            query_start_loc = self._metadata_tensor(attn_metadata, "query_start_loc")
            max_seqlen_q = int(getattr(decode, "max_query_len", 0))
            causal = False
        if not isinstance(query_start_loc, torch.Tensor) or max_seqlen_q <= 0:
            return None
        query_starts_source = query_start_loc
        seq_lens_source = self._metadata_tensor(attn_metadata, "seq_lens")
        max_seq_len = int(getattr(attn_metadata, "max_seq_len", block_table.size(1) * block_size))
        configured_kv_limit = _rocm_paged_kv_max_tokens()
        kernel_max_seqlen_k = (
            max_seq_len if configured_kv_limit is None else min(max_seq_len, configured_kv_limit)
        )
        page_count = min(
            block_table.size(1),
            (max_seq_len + block_size - 1) // block_size,
        )
        key = (
            mode,
            unified,
            _tensor_cache_token(query_starts_source),
            _tensor_cache_token(seq_lens_source),
            _tensor_cache_token(block_table),
            sequence_count,
            num_actual,
            max_seqlen_q,
            max_seq_len,
            kernel_max_seqlen_k,
            page_count,
        )
        owner_id = id(cache_owner)
        if (
            self._rocm_paged_metadata_key == key
            and owner_id not in self._rocm_paged_metadata_owners
            and self._rocm_paged_metadata_value is not None
        ):
            self._rocm_paged_metadata_owners.add(owner_id)
            return self._rocm_paged_metadata_value, True

        query_start_loc = query_starts_source.to(device=block_table.device, dtype=torch.int32)
        if not query_start_loc.is_contiguous():
            query_start_loc = query_start_loc.contiguous()
        seq_lens = seq_lens_source.to(device=block_table.device, dtype=torch.int32)
        if not seq_lens.is_contiguous():
            seq_lens = seq_lens.contiguous()
        # Graph metadata is request-level while packed Q is query-token-level.
        # Expand decode page rows to query rows without materializing KV.
        seq_of_token = None
        if unified:
            query_start_loc = query_start_loc[: sequence_count + 1]
            seq_lens = seq_lens[:sequence_count]
            active_rows = seq_lens > 0
            seqused_k = seq_lens
            pages = block_table[:sequence_count, :page_count]
            if mode == "decode" and num_actual == sequence_count:
                seq_of_token = torch.arange(
                    num_actual, dtype=torch.int32, device=block_table.device
                )
            else:
                tokens = torch.arange(num_actual, dtype=torch.int32, device=block_table.device)
                seq_of_token = torch.searchsorted(query_start_loc[1:], tokens, right=True).to(
                    torch.int32
                )
        elif mode == "decode":
            query_starts = query_start_loc[: sequence_count + 1]
            query_ends = query_starts[1:]
            query_indices = torch.arange(num_actual, dtype=torch.int32, device=block_table.device)
            request_indices = torch.searchsorted(query_ends, query_indices, right=True).to(
                dtype=torch.long
            )
            request_indices = request_indices.clamp_max(sequence_count - 1)
            request_query_ends = query_ends.index_select(0, request_indices)
            request_seq_lens = seq_lens.index_select(0, request_indices)
            active_queries = query_indices < query_starts[-1]
            seqused_k = request_seq_lens - (request_query_ends - query_indices) + 1
            seqused_k = torch.where(active_queries, seqused_k, torch.ones_like(seqused_k))
            pages = block_table.index_select(0, request_indices)[:, :page_count]
            query_start_loc = torch.arange(
                num_actual + 1, dtype=torch.int32, device=block_table.device
            )
            sequence_count = num_actual
            max_seqlen_q = 1
            active_rows = active_queries & (request_seq_lens > 0)
        else:
            query_start_loc = query_start_loc[: sequence_count + 1]
            seq_lens = seq_lens[:sequence_count]
            active_rows = seq_lens > 0
            seqused_k = seq_lens
            pages = block_table[:sequence_count, :page_count]
        if not pages.is_contiguous():
            pages = pages.contiguous()
        if mode != "decode" and not unified:
            active_rows = seqused_k > 0
        if configured_kv_limit is not None:
            # Zero-length rows are legal vLLM graph padding.  They must not
            # trip the bound assertion when a dynamic decode batch shrinks.
            torch._assert_async(
                torch.all((seq_lens >= 0) & (seq_lens <= kernel_max_seqlen_k)),
                "vLLM sequence length exceeds RL_KERNEL_ROCM_PAGED_KV_MAX_TOKENS",
            )
        pages = pages.to(dtype=torch.int32)
        # vLLM CUDA/HIP graphs retain padded request rows after a request
        # finishes.  Their sequence length is zero and their page-table row
        # is not guaranteed to contain a valid physical page.  AITER CK does
        # not accept either state; route inactive rows to page 0 and clamp
        # their logical length. vLLM ignores outputs for graph-padding rows.
        # CK looks up complete 128-token KV tiles before applying its logical
        # mask. Unused columns must be valid even for active request rows.
        # Reuse the row's first live page so masked loads see initialized KV.
        safe_page = torch.where(active_rows, pages[:, 0], torch.zeros_like(seqused_k))
        columns = torch.arange(page_count, dtype=torch.int32, device=pages.device)
        live_columns = active_rows[:, None] & (columns[None, :] * block_size < seqused_k[:, None])
        pages = torch.where(live_columns, pages, safe_page[:, None])
        tile_pages = max(1, 128 // block_size)
        guard_columns = (-page_count) % tile_pages
        if guard_columns:
            pages = torch.cat((pages, safe_page[:, None].expand(-1, guard_columns)), dim=1)
            page_count += guard_columns
        seq_lens_for_kernel = seqused_k.clamp_min(1)
        indptr_key = (
            block_table.device.type,
            block_table.device.index,
            sequence_count,
            page_count,
        )
        kv_indptr = self._rocm_kv_indptr_cache.get(indptr_key)
        if kv_indptr is None:
            kv_indptr = (
                torch.arange(
                    sequence_count + 1,
                    dtype=torch.int32,
                    device=block_table.device,
                )
                * page_count
            )
            self._rocm_kv_indptr_cache[indptr_key] = kv_indptr
        value = {
            "mode": mode,
            "sequence_count": sequence_count,
            "page_count": page_count,
            "pages": pages,
            "seqused_k": seq_lens_for_kernel,
            "cu_seqlens_q": query_start_loc,
            "kv_indptr": kv_indptr,
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_k": kernel_max_seqlen_k,
            "configured_kv_limit": configured_kv_limit,
            "causal": causal,
            "seq_of_token": seq_of_token,
        }
        self._rocm_paged_metadata_key = key
        self._rocm_paged_metadata_owners = {owner_id}
        self._rocm_paged_metadata_value = value
        return value, False

    def _rocm_direct_paged(
        self,
        impl: Any,
        layer: Any,
        query: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: Any,
        runtime: Any,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        *,
        tp_world: int,
        num_actual: int,
    ) -> torch.Tensor | None:
        direct = getattr(runtime, "forward_paged_varlen_with_lse", None)
        if not callable(direct):
            return None
        metadata_result = self._rocm_direct_paged_metadata(
            attn_metadata,
            block_table=block_table,
            block_size=key_cache.size(1),
            num_actual=num_actual,
            cache_owner=layer,
            runtime_core=getattr(runtime, "_core", None),
        )
        if metadata_result is None:
            return None
        metadata, reused = metadata_result
        if not reused:
            self._validate_page_bounds_once(
                [{"pages": metadata["pages"]}],
                num_cache_blocks=key_cache.size(0),
            )
        query_ready = query.narrow(0, 0, num_actual)
        if not query_ready.is_contiguous():
            query_ready = query_ready.contiguous()
        output_heads = output.view(output.size(0), impl.num_heads, impl.head_size)
        output_ready = output_heads.narrow(0, 0, num_actual)
        result = direct(
            query_ready,
            key_cache,
            value_cache,
            page_table=metadata["pages"],
            seqused_k=metadata["seqused_k"],
            cu_seqlens_q=metadata["cu_seqlens_q"],
            kv_indptr=metadata["kv_indptr"],
            max_seqlen_q=metadata["max_seqlen_q"],
            max_seqlen_k=metadata["max_seqlen_k"],
            causal=metadata["causal"],
            scale=float(impl.scale),
            out=output_ready,
            return_lse=False,
            page_table_validated=True,
        )
        if result.out.data_ptr() != output_ready.data_ptr():
            output_ready.copy_(result.out)
        if num_actual < output.size(0):
            output[num_actual:].zero_()
        operator_provenance = _compact_attention_provenance(result.provenance)
        projection_collective_backend = "none"
        if tp_world > 1:
            projection_collective_backend = "unbound"
            if self._projection_collective_backend is not None:
                projection_collective_backend = self._projection_collective_backend() or "unbound"
        self._record_phase_provenance(
            metadata["mode"],
            {
                "framework_layout": "vllm_paged_kv",
                "materialization": "direct_vllm_paged_kv_to_aiter_batch_prefill_ck",
                "dense_kv_materialized": False,
                "tp_world_size": tp_world,
                "runtime_platform": "rocm",
                "triton_used": True,
                "attention_phase": metadata["mode"],
                "sequence_count": metadata["sequence_count"],
                "query_token_count": num_actual,
                "max_seqlen_k": metadata["max_seqlen_k"],
                "configured_kv_limit": metadata["configured_kv_limit"],
                "launch_group_count": 1,
                "metadata_source": "vllm_gpu_sequence_level",
                "metadata_reused_across_layers": reused,
                "deterministic_projection": self._deterministic_projection_provenance("rocm"),
                "deterministic_all_reduce_backend": projection_collective_backend,
                "direct_output_buffer": True,
                "operator": operator_provenance,
            },
        )
        return output

    def _materialization_groups(
        self,
        attn_metadata: Any,
        *,
        query: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        num_actual: int,
        cache_owner: Any | None = None,
        include_host_lengths: bool = False,
        page_bounds_epoch_factory: Callable[[], object] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Build one paged launch from vLLM's graph-replayable GPU metadata."""

        query_starts_source = self._metadata_tensor(
            attn_metadata, "query_start_loc", "query_start_loc_cpu"
        )
        seq_lens_source = self._metadata_tensor(attn_metadata, "seq_lens", "seq_lens_cpu")
        if num_actual == 0:
            return [], {
                "row_count": 0,
                "query_position_range": [None, None],
                "kv_token_range": [None, None],
                "launch_group_count": 0,
                "metadata_source": "vllm_gpu",
            }

        max_seq_len = int(getattr(attn_metadata, "max_seq_len", block_table.size(1) * block_size))
        page_count = min(block_table.size(1), (max_seq_len + block_size - 1) // block_size)
        cache_key = (
            _tensor_cache_token(query_starts_source),
            _tensor_cache_token(seq_lens_source),
            _tensor_cache_token(block_table),
            query.device.type,
            query.device.index,
            num_actual,
            block_size,
            page_count,
            include_host_lengths,
            (
                None
                if page_bounds_epoch_factory is None
                else id(getattr(page_bounds_epoch_factory, "__self__", page_bounds_epoch_factory))
            ),
        )
        owner_id = id(cache_owner) if cache_owner is not None else None
        # Resolve the cross-layer cache before scheduling any GPU metadata work.
        # Repeating an owner still forces the first layer of the next forward to miss.
        if (
            owner_id is not None
            and self._metadata_cache_key == cache_key
            and owner_id not in self._metadata_cache_owners
            and self._metadata_cache_value is not None
        ):
            self._metadata_cache_owners.add(owner_id)
            groups, cached_summary = self._metadata_cache_value
            return groups, {**cached_summary, "metadata_reused_across_layers": True}

        query_starts = query_starts_source.to(device=query.device, dtype=torch.int32)
        seq_lens = seq_lens_source.to(device=query.device, dtype=torch.int32)
        query_indices = torch.arange(num_actual, dtype=torch.int32, device=query.device)
        query_ends = query_starts[1:]
        request_indices = torch.searchsorted(query_ends, query_indices, right=True).to(
            dtype=torch.long
        )
        active_queries = query_indices < query_starts[-1]
        request_indices = request_indices.clamp_max(seq_lens.numel() - 1)
        request_query_ends = query_ends.index_select(0, request_indices)
        request_seq_lens = seq_lens.index_select(0, request_indices)
        seqused_k = request_seq_lens - (request_query_ends - query_indices) + 1
        seqused_k = torch.where(
            active_queries,
            seqused_k,
            torch.ones_like(seqused_k),
        )
        cached_lengths = (
            tuple(int(value) for value in seqused_k.tolist()) if include_host_lengths else None
        )

        pages = (
            block_table.index_select(0, request_indices)[:, :page_count]
            .to(dtype=torch.int32)
            .contiguous()
        )
        # vLLM fills the page-table rows of padded graph slots with -1. Their one-token read must
        # stay inside the KV cache, so point it at page 0. vLLM ignores the output of these slots.
        pages = pages.masked_fill(~active_queries[:, None], 0)
        cu_seqlens_q = torch.arange(num_actual + 1, dtype=torch.int32, device=query.device)
        kv_indptr = cu_seqlens_q * page_count
        groups = [
            {
                "page_count": page_count,
                "pages": pages,
                "query_indices": query_indices,
                "query_start": 0,
                "query_count": num_actual,
                "query_contiguous": True,
                "seqused_k": seqused_k,
                "cached_lengths": cached_lengths,
                "page_bounds_epoch": (
                    None if page_bounds_epoch_factory is None else page_bounds_epoch_factory()
                ),
                "cu_seqlens_q": cu_seqlens_q,
                "kv_indptr": kv_indptr,
            }
        ]
        summary = {
            "row_count": num_actual,
            "query_position_range": "device_dynamic",
            "kv_token_range": "device_dynamic",
            "launch_group_count": 1,
            "metadata_source": "vllm_gpu",
            "metadata_reused_across_layers": False,
        }
        if owner_id is not None:
            # The first repeated layer marks the next model forward (or graph
            # capture), so dynamic metadata is re-derived instead of frozen.
            self._metadata_cache_key = cache_key
            self._metadata_cache_owners = {owner_id}
            self._metadata_cache_value = (groups, summary)
        return groups, summary

    @staticmethod
    def _validate_page_bounds_once(
        groups: list[dict[str, Any]],
        *,
        num_cache_blocks: int,
    ) -> None:
        for group in groups:
            pages = group["pages"]
            bounds_ok = torch.all((pages >= 0) & (pages < num_cache_blocks))
            if pages.is_cuda:
                torch._assert_async(bounds_ok, "page_table entries are outside the KV cache")
            elif not bool(bounds_ok.item()):
                raise ValueError("page_table entries are outside the KV cache")

    def __call__(
        self,
        impl: Any,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise UnsupportedGroupPath("strict vLLM Attention does not support quantized output")
        if attn_metadata is None:
            if output is None:
                raise RuntimeError("vLLM profiling Attention requires an output buffer")
            return output.zero_()
        if query.ndim != 3:
            raise UnsupportedGroupPath("vLLM query must use [tokens, heads, head_dim]")
        runtime_platform = _require_attention_accelerator(query)

        num_actual = int(getattr(attn_metadata, "num_actual_tokens", query.size(0)))
        if num_actual < 0 or num_actual > query.size(0):
            raise RuntimeError("vLLM num_actual_tokens is outside the query buffer")
        if output is None:
            output = torch.empty(
                (query.size(0), impl.num_heads * impl.head_size),
                dtype=query.dtype,
                device=query.device,
            )
        if output.size(0) < num_actual:
            raise RuntimeError("vLLM output buffer is smaller than num_actual_tokens")
        output_heads = output.view(output.size(0), impl.num_heads, impl.head_size)
        if self._tp_coordinates is None:
            self._tp_coordinates = _vllm_tp_coordinates()
        tp_world, tp_rank, tp_group = self._tp_coordinates
        operator = self._handle.get(
            query,
            topology={
                "world_size": tp_world,
                "tensor_parallel_size": tp_world,
                "context_parallel_size": 1,
            },
        )
        runtime = operator.bind_accelerator_runtime(query)
        page_bounds_epoch_factory: Callable[[], object] | None = None
        if runtime_platform == "rocm":
            candidate_factory = getattr(runtime, "new_page_bounds_epoch", None)
            if callable(candidate_factory):
                page_bounds_epoch_factory = candidate_factory
        block_table = self._metadata_tensor(attn_metadata, "block_table", "block_table_tensor")
        key_cache, value_cache = _vllm_kv_cache_views(
            kv_cache,
            head_size=int(impl.head_size),
            num_kv_heads=int(impl.num_kv_heads),
            platform=runtime_platform,
        )
        if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
            raise UnsupportedGroupPath("strict vLLM Attention requires an unquantized KV cache")
        if self._pcp is not None:
            result = self._pcp.forward(
                runtime, impl, query, output, attn_metadata, key_cache, value_cache, block_table
            )
            self._record_phase_provenance(
                "pcp",
                {
                    "framework_layout": "vllm_pcp_interleaved_kv",
                    "cp_world_size": self._pcp.world,
                    "cp_rank": self._pcp.rank,
                    "tp_world_size": tp_world,
                    "runtime_platform": runtime_platform,
                    "deterministic_projection": self._deterministic_projection_provenance(
                        runtime_platform
                    ),
                    "kv_storage": "token_sharded",
                    "attention_queries": "disjoint_cp_partitions",
                    "attention_merge": "rank_ordered_output_gather_no_reduction",
                    "fallback": False,
                },
            )
            return result
        if runtime_platform == "rocm":
            direct_output = self._rocm_direct_paged(
                impl,
                layer,
                query,
                output,
                attn_metadata,
                runtime,
                key_cache,
                value_cache,
                block_table,
                tp_world=tp_world,
                num_actual=num_actual,
            )
            if direct_output is not None:
                return direct_output
            prefill_output = self._rocm_dense_prefill(
                impl,
                query,
                key,
                value,
                output,
                attn_metadata,
                runtime,
                tp_rank=tp_rank,
                tp_world=tp_world,
                num_actual=num_actual,
            )
            if prefill_output is not None:
                return prefill_output
        block_size = key_cache.size(1)
        groups, metadata_summary = self._materialization_groups(
            attn_metadata,
            query=query,
            block_table=block_table,
            block_size=block_size,
            num_actual=num_actual,
            cache_owner=layer,
            include_host_lengths=runtime_platform == "rocm",
            page_bounds_epoch_factory=page_bounds_epoch_factory,
        )
        page_table_validated = False
        if runtime_platform == "rocm":
            if not metadata_summary["metadata_reused_across_layers"]:
                self._validate_page_bounds_once(
                    groups,
                    num_cache_blocks=key_cache.size(0),
                )
            page_table_validated = True
        last_operator_provenance: dict[str, Any] = {}
        next_query_row = 0
        for group in groups:
            if not group["query_contiguous"] or group["query_start"] != next_query_row:
                break
            next_query_row += int(group["query_count"])
        direct_output_buffer = bool(groups) and next_query_row == num_actual
        if not direct_output_buffer:
            output.zero_()
        elif num_actual < output.size(0):
            output[num_actual:].zero_()
        for group in groups:
            page_count = int(group["page_count"])
            pages = group["pages"]
            query_indices = group["query_indices"]
            runtime_out = None
            output_group = None
            if group["query_contiguous"]:
                query_start = int(group["query_start"])
                query_count = int(group["query_count"])
                q_ready = query.narrow(0, query_start, query_count).unsqueeze(2)
                output_group = output_heads.narrow(0, query_start, query_count)
                runtime_out = output_group.unsqueeze(2)
            else:
                q_ready = query.index_select(0, query_indices).unsqueeze(2).contiguous()
            runtime_kwargs = {
                "page_table": pages,
                "seqused_k": group["seqused_k"],
                "max_seqlen_k": page_count * block_size,
                "scale": float(impl.scale),
                "out": runtime_out,
            }
            if runtime_platform == "rocm":
                runtime_kwargs["cached_lengths"] = group["cached_lengths"]
                if group["page_bounds_epoch"] is not None:
                    runtime_kwargs["page_bounds_epoch"] = group["page_bounds_epoch"]
                runtime_kwargs["return_lse"] = False
                runtime_kwargs["page_table_validated"] = page_table_validated
                runtime_kwargs["cu_seqlens_q"] = group["cu_seqlens_q"]
                runtime_kwargs["kv_indptr"] = group["kv_indptr"]
            result = runtime.forward_paged_with_lse(
                q_ready,
                key_cache,
                value_cache,
                **runtime_kwargs,
            )
            result_output = result.out.squeeze(2)
            if group["query_contiguous"]:
                assert output_group is not None
                if result_output.data_ptr() != output_group.data_ptr():
                    output_group.copy_(result_output)
            else:
                output_heads.index_copy_(0, query_indices, result.out.squeeze(2))
            last_operator_provenance = _compact_attention_provenance(result.provenance)
        projection_collective_backend = "none"
        if runtime_platform == "rocm" and tp_world > 1:
            projection_collective_backend = "unbound"
            if self._projection_collective_backend is not None:
                projection_collective_backend = self._projection_collective_backend() or "unbound"
        phase = "decode" if int(getattr(attn_metadata, "num_decodes", 0)) > 0 else "prefill"
        # Layers that ran the same way share one record. The rest of it is fixed for the process.
        record_key = (
            last_operator_provenance,
            metadata_summary,
            direct_output_buffer,
            projection_collective_backend,
        )
        if self._phase_keys.get(phase) == record_key:
            self._last_phase = phase
            return output
        self._record_phase_provenance(
            phase,
            {
                "framework_layout": "vllm_paged_kv",
                "materialization": (
                    "direct_vllm_paged_kv_to_aiter_batch_prefill_ck"
                    if runtime_platform == "rocm"
                    else "direct_paged_fa4"
                ),
                "dense_kv_materialized": False,
                "tp_world_size": tp_world,
                "tp_group_bound": tp_group is not None,
                "runtime_platform": runtime_platform,
                "triton_used": runtime_platform == "rocm",
                "deterministic_projection": self._deterministic_projection_provenance(
                    runtime_platform
                ),
                "deterministic_all_reduce_backend": projection_collective_backend,
                "direct_output_buffer": direct_output_buffer,
                **metadata_summary,
                "operator": last_operator_provenance,
            },
            key=record_key,
        )
        return output


def _is_quantized_projection(projection: Any) -> bool:
    quant_method = getattr(projection, "quant_method", None)
    if quant_method is None:
        return False
    try:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    except ImportError:
        return type(quant_method).__name__ != "UnquantizedLinearMethod"
    return not isinstance(quant_method, UnquantizedLinearMethod)


class VllmFFNOperator:
    backend_id = FFN_BACKEND_ID

    def __init__(
        self,
        handle: SemanticOperatorHandle | None = None,
        *,
        deterministic_collectives: bool = True,
        integration: FrameworkOperatorIntegration | None = None,
    ) -> None:
        if _npu_available():
            from rl_engine.backends.ascend.ffn.ffn import BACKEND_ID

            self.backend_id = BACKEND_ID
        self._handle = handle or SemanticOperatorHandle(
            target="rollout", semantic_op="ffn", backend_id=self.backend_id
        )
        self._last_provenance: dict[str, Any] = {}
        self._packed_inference_binding: tuple[int, int, str] | None = None
        self._deterministic_collectives = deterministic_collectives
        self._integration = integration
        self._cp_world: int | None = None

    @property
    def provenance(self) -> Mapping[str, Any]:
        return {
            "interface": "vllm.qwen3.mlp.forward",
            "operator": self.backend_id,
            "fallback": False,
            "semantic_instance": self._handle.provenance,
            "execution": dict(self._last_provenance),
        }

    @staticmethod
    def _validate_npu_projections(module: Any) -> None:
        if (
            getattr(module.gate_up_proj, "bias", None) is not None
            or getattr(module.down_proj, "bias", None) is not None
        ):
            raise RuntimeError("strict Ascend FFN requires bias-free projections")

    def bind_packed_inference(self, module: Any) -> tuple[int, int]:
        """Bind vLLM's TP group before torch.compile captures the model."""

        fused_gate_up = _weight(module.gate_up_proj, "gate_up_proj")
        down = _weight(module.down_proj, "down_proj")
        # Bind may run while weights are still on CPU in unit tests; hard
        # accelerator checks belong in ``__call__``.
        if fused_gate_up.device.type == "npu":
            self._validate_npu_projections(module)
            runtime_platform = "npu"
        elif torch.version.hip is not None:
            runtime_platform = "rocm"
        else:
            runtime_platform = "cuda"
        tp_world, tp_group, _ = self._tp_groups(module)
        if runtime_platform == "npu" and tp_world != 1:
            raise RuntimeError(f"strict Ascend rollout FFN requires TP=1, got TP={tp_world}")
        if self._integration is not None and self._deterministic_collectives:
            self._cp_world = _vllm_cp_world()
        operator = self._handle.get(
            fused_gate_up,
            topology={
                "world_size": tp_world,
                "tensor_parallel_size": tp_world,
                "context_parallel_size": 1,
            },
        )
        if not self._deterministic_collectives:
            backend = "none" if tp_world == 1 else "vllm.tensor_model_parallel_all_reduce"
            self._packed_inference_binding = (0, tp_world, backend)
            return 0, tp_world
        prepare = getattr(operator, "prepare_packed_inference", None)
        if not callable(prepare):
            raise RuntimeError("strict FFN backend lacks packed inference preparation")
        collective_handle, bound_tp_world = prepare(
            fused_gate_up,
            down,
            tp_group=tp_group,
        )
        backend_id = (
            "none"
            if bound_tp_world == 1
            else "deterministic_all_reduce.ipc_localized_fixed_tree.v1"
        )
        resolve_backend = getattr(operator, "packed_inference_backend_id", None)
        if callable(resolve_backend) and collective_handle:
            backend_id = str(resolve_backend(collective_handle))
        self._packed_inference_binding = (
            collective_handle,
            bound_tp_world,
            backend_id,
        )
        self._set_runtime_provenance(tp_world, backend_id, runtime_platform=runtime_platform)
        return collective_handle, bound_tp_world

    @staticmethod
    def invalid_weight_reason(module: Any) -> str | None:
        for name in ("gate_up_proj", "down_proj"):
            projection = getattr(module, name)
            if _is_quantized_projection(projection):
                continue
            weight = getattr(projection, "weight", None)
            if isinstance(weight, torch.Tensor) and weight.ndim != 2:
                return f"{name}.weight must be two-dimensional"
        return None

    @staticmethod
    def unsupported_reason(module: Any) -> str | None:
        for projection in (module.gate_up_proj, module.down_proj):
            if _is_quantized_projection(projection):
                return "deterministic Qwen FFN requires unquantized weights"
            if getattr(projection, "bias", None) is not None:
                return "deterministic Qwen FFN requires bias-free projections"
            if not isinstance(getattr(projection, "weight", None), torch.Tensor):
                return "deterministic Qwen FFN requires unquantized weights"
        return None

    def _tp_groups(self, module: Any) -> tuple[int, Any, Any]:
        if self._integration is None or not torch.distributed.is_initialized():
            world, _, group = _vllm_tp_coordinates()
            return world, group, group
        coordinator = getattr(module, "tp_group", None)
        if coordinator is None:
            coordinator = _vllm_tp_coordinator()
        cpu_group = getattr(coordinator, "cpu_group", None)
        device_group = getattr(coordinator, "device_group", coordinator)
        if device_group is None:
            device_group = cpu_group if cpu_group is not None else torch.distributed.group.WORLD
        preflight_group = cpu_group if cpu_group is not None else device_group
        return torch.distributed.get_world_size(device_group), device_group, preflight_group

    def _resolve_preflight(self, module: Any, reason: str | None) -> str | None:
        if not torch.distributed.is_initialized():
            return reason
        world, _, group = self._tp_groups(module)
        return resolve_group_preflight(reason, group, world)

    def preflight_fatal_reason(self, module: Any) -> str | None:
        return self._resolve_preflight(module, self.invalid_weight_reason(module))

    def preflight_reason(self, module: Any) -> str | None:
        return self._resolve_preflight(module, self.unsupported_reason(module))

    def record_collective(self, output: torch.Tensor) -> None:
        if self._integration is None or not self._deterministic_collectives:
            return
        if self._packed_inference_binding is not None and self._cp_world is not None:
            _, tp_world, backend = self._packed_inference_binding
            self._integration.record_collective_execution(
                "ffn_collective",
                tp_world=tp_world,
                cp_world=self._cp_world,
                backend=f"rlkernel.{backend}" if backend != "none" else "none",
                dependency=output,
            )

    def _set_runtime_provenance(
        self,
        tp_world: int,
        deterministic_all_reduce_backend: str = "unbound",
        *,
        runtime_platform: str | None = None,
    ) -> None:
        if runtime_platform is None:
            runtime_platform = "rocm" if torch.version.hip is not None else "cuda"
        if runtime_platform == "npu":
            if tp_world != 1:
                raise RuntimeError(f"strict Ascend rollout FFN requires TP=1, got TP={tp_world}")
            self._last_provenance = {
                "framework_layout": "vllm_tensor_parallel",
                "tp_world_size": tp_world,
                "runtime_platform": "npu",
                "actual_backend": "rlkernel.ascend.det_gemm_swiglu",
                "gemm_backend": "rlkernel.ascend.det_gemm",
                "fallback": False,
                "gate_up_projection": "separate_linear",
                "deterministic_all_reduce_backend": (
                    "none"
                    if deterministic_all_reduce_backend in {"none", "unbound"}
                    else deterministic_all_reduce_backend
                ),
                "triton_used": False,
            }
            return
        self._last_provenance = {
            "framework_layout": "vllm_tensor_parallel",
            "tp_world_size": tp_world,
            "runtime_platform": runtime_platform,
            "actual_backend": f"rlkernel.{runtime_platform}.det_gemm_swiglu",
            "gemm_backend": det_gemm_backend_id(),
            "fallback": False,
            "gate_up_projection": "packed_single_launch",
            "deterministic_all_reduce_backend": deterministic_all_reduce_backend,
            "triton_used": runtime_platform == "rocm",
        }

    def __call__(self, module: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._integration is not None:
            if (fatal := self.preflight_fatal_reason(module)) is not None:
                raise ValueError(fatal)
            if (reason := self.preflight_reason(module)) is not None:
                raise UnsupportedGroupPath(reason)
        runtime_platform = _require_ffn_accelerator(hidden_states)
        if runtime_platform == "npu":
            self._validate_npu_projections(module)
        fused_gate_up = _weight(module.gate_up_proj, "gate_up_proj").contiguous()
        down = _weight(module.down_proj, "down_proj").contiguous()
        tp_world, tp_group, _ = self._tp_groups(module)
        if runtime_platform == "npu" and tp_world != 1:
            raise RuntimeError(f"strict Ascend rollout FFN requires TP=1, got TP={tp_world}")
        operator = self._handle.get(
            hidden_states,
            topology={
                "world_size": tp_world,
                "tensor_parallel_size": tp_world,
                "context_parallel_size": 1,
            },
        )
        bound_backend = "unbound"
        if not self._deterministic_collectives:
            from vllm.distributed import tensor_model_parallel_all_reduce

            output = operator.packed_inference(
                hidden_states,
                fused_gate_up,
                down,
                collective_handle=0,
                tp_world_size=1,
                deterministic_collectives=False,
            )
            if tp_world > 1:
                output = tensor_model_parallel_all_reduce(output)
            return output
        if self._packed_inference_binding is not None:
            bound_backend = self._packed_inference_binding[2]
        self._set_runtime_provenance(tp_world, bound_backend, runtime_platform=runtime_platform)
        if self._packed_inference_binding is not None:
            collective_handle, bound_tp_world, _ = self._packed_inference_binding
            if bound_tp_world != tp_world:
                raise RuntimeError("packed rollout FFN TP topology changed after binding")
            output = operator.packed_inference(
                hidden_states,
                fused_gate_up,
                down,
                collective_handle=collective_handle,
                tp_world_size=bound_tp_world,
            )
        else:
            if torch._dynamo.is_compiling():
                raise RuntimeError("packed rollout FFN was not bound before torch.compile capture")
            gate, up = _split_gate_up(fused_gate_up, "gate_up_proj")
            output = operator(
                hidden_states,
                gate,
                up,
                down,
                tp_group=tp_group,
                sequence_parallel=False,
                deterministic=True,
            )
        self.record_collective(output)
        return output


def _full_vocab_contract(logits: torch.Tensor) -> LogprobContract:
    dtype = {
        torch.bfloat16: LogprobDType.BF16,
        torch.float16: LogprobDType.FP16,
        torch.float32: LogprobDType.FP32,
    }.get(logits.dtype)
    if dtype is None:
        raise RuntimeError(f"unsupported vLLM logit dtype {logits.dtype}")
    tokens, vocab = logits.shape
    return LogprobContract(
        role=LogprobRole.INFER,
        dtype=dtype,
        mask=MaskSpec(num_tokens=tokens, active_mask=(True,) * tokens),
        sharding=LogprobShardingSpec(
            tp_rank=0,
            tp_world_size=1,
            vocab_shard_bounds=((0, vocab),),
            real_vocab_size=vocab,
            padded_vocab_size=vocab,
        ),
        reduction=LogprobReductionSpec(),
    )


def _diagnostic_vocab_contract(
    logits: torch.Tensor,
    *,
    real_vocab_size: int | None,
    padded_vocab_size: int | None,
) -> LogprobContract | None:
    if real_vocab_size is None or padded_vocab_size is None:
        return None
    if real_vocab_size <= 0 or padded_vocab_size <= 0:
        return None
    if real_vocab_size > padded_vocab_size:
        return None
    tokens, vocab = logits.shape
    if padded_vocab_size != vocab:
        return None
    if padded_vocab_size % DEFAULT_NUM_VOCAB_TILES:
        return None
    dtype = {
        torch.bfloat16: LogprobDType.BF16,
        torch.float16: LogprobDType.FP16,
        torch.float32: LogprobDType.FP32,
    }.get(logits.dtype)
    if dtype is None:
        return None
    return LogprobContract(
        role=LogprobRole.INFER,
        dtype=dtype,
        mask=MaskSpec(num_tokens=tokens, active_mask=(True,) * tokens),
        sharding=LogprobShardingSpec(
            tp_rank=0,
            tp_world_size=1,
            vocab_shard_bounds=((0, padded_vocab_size),),
            real_vocab_size=real_vocab_size,
            padded_vocab_size=padded_vocab_size,
        ),
        reduction=LogprobReductionSpec(),
    )


def _sampling_filter_active(value: Any, predicate: Any) -> bool:
    """True when a vLLM top-p/top-k parameter would drop vocabulary mass."""

    if value is None:
        return False
    values = value.detach() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if values.numel() == 0:
        return False
    if values.device.type != "cpu":
        values = values.to("cpu")
    return bool(predicate(values))


def _reject_unsupported_npu_sampling(sampling_metadata: Any, *, vocab_size: int) -> None:
    """Fail closed when Ascend selected logp would ignore top-p or top-k.

    ``from_local_logits`` scores the full vocabulary. vLLM disables top-p at
    1.0 and top-k at ``<= 0``; any tighter setting changes the sampled
    distribution and must not be dropped silently.
    """

    temperature = getattr(sampling_metadata, "temperature", None)
    if isinstance(temperature, torch.Tensor):
        invalid = not bool((torch.isfinite(temperature) & (temperature >= 0)).all())
    else:
        invalid = temperature is not None and (not math.isfinite(temperature) or temperature < 0)
    if invalid:
        raise ValueError("Ascend sampling temperature must be finite and non-negative")
    if getattr(sampling_metadata, "max_num_logprobs", 0) in (None, -1):
        ids = getattr(sampling_metadata, "logprob_token_ids", None)
        if ids is None or (ids.numel() == 0 if isinstance(ids, torch.Tensor) else len(ids) == 0):
            raise RuntimeError("strict Ascend LogP requires sampled-token logprobs")
    top_p = getattr(sampling_metadata, "top_p", None)
    top_k = getattr(sampling_metadata, "top_k", None)
    active: list[str] = []
    if _sampling_filter_active(top_p, lambda values: (values != 1).any()):
        active.append("top_p")
    if _sampling_filter_active(
        top_k,
        lambda values: (~torch.isfinite(values) | ((values > 0) & (values < vocab_size))).any(),
    ):
        active.append("top_k")
    if _sampling_filter_active(getattr(sampling_metadata, "min_p", None), lambda x: (x != 0).any()):
        active.append("min_p")
    no_penalties = getattr(sampling_metadata, "no_penalties", None)
    if no_penalties is None:
        for penalty in ("presence_penalties", "frequency_penalties", "repetition_penalties"):
            default = 1 if penalty == "repetition_penalties" else 0
            if _sampling_filter_active(
                getattr(sampling_metadata, penalty, None),
                lambda x, neutral=default: (x != neutral).any(),
            ):
                active.append(penalty)
    elif not no_penalties:
        active.append("penalties")
    if getattr(sampling_metadata, "allowed_token_ids_mask", None) is not None:
        active.append("allowed_token_ids_mask")
    if getattr(sampling_metadata, "bad_words_token_ids", None):
        active.append("bad_words_token_ids")
    budget = getattr(sampling_metadata, "thinking_budget_state_holder", None)
    if budget is not None and budget.has_tracked_requests():
        active.append("thinking budget")
    # vLLM keeps the built-in processors installed even for unfiltered batches.
    processors = getattr(sampling_metadata, "logitsprocs", None)
    state_fields = {
        "MinPLogitsProcessor": "min_p_count",
        "MinTokensLogitsProcessor": "min_toks",
        "LogitBiasLogitsProcessor": "biases",
    }
    groups: tuple[Any, ...]
    if isinstance(processors, (list, tuple)):
        groups = (processors,)
    elif processors is None:
        groups = ()
    elif hasattr(processors, "argmax_invariant") or hasattr(processors, "non_argmax_invariant"):
        groups = (
            getattr(processors, "argmax_invariant", ()),
            getattr(processors, "non_argmax_invariant", ()),
        )
    else:
        raise RuntimeError("unsupported Ascend logitsprocs container")
    for group in groups:
        for processor in group:
            name = type(processor).__name__
            field = state_fields.get(name)
            state = getattr(processor, field, True) if field else True
            if isinstance(state, torch.Tensor):
                state = state.numel() > 0
            if state:
                active.append(name)
    if active:
        raise RuntimeError(
            "NPU from_local_logits does not support "
            + " or ".join(active)
            + "; disable filters and penalties for full-vocabulary scoring."
        )


class VllmLogpOperator:
    """Keep sampling, then replace sampled-token logp with the selected contract."""

    def __init__(
        self,
        native_forward: Any,
        *,
        worker_sampler: bool = False,
        strict_linear_logp: bool = False,
        deterministic_collectives: bool = True,
        integration: FrameworkOperatorIntegration | None = None,
    ) -> None:
        self._native_forward = native_forward
        self._worker_sampler = worker_sampler
        self._strict_linear_logp = strict_linear_logp
        self._linear_logp = (
            LinearLogpWrapper(
                **({} if deterministic_collectives else {"deterministic_collectives": False})
            )
            if strict_linear_logp
            else None
        )
        self._integration = integration
        self._last_provenance: dict[str, Any] = {}

    @property
    def backend_id(self) -> str:
        if self._strict_linear_logp:
            assert self._linear_logp is not None
            return self._linear_logp.backend_id
        return LOGP_BACKEND_ID

    @property
    def provenance(self) -> Mapping[str, Any]:
        return dict(self._last_provenance)

    def _replace_sampled_value(
        self,
        result: Any,
        *,
        token_ids: torch.Tensor,
        selected: torch.Tensor,
        provenance: Mapping[str, Any],
    ) -> Any:
        logprobs_tensors = getattr(result, "logprobs_tensors", None)
        if logprobs_tensors is None:
            raise RuntimeError(
                "strict vLLM Logp requires sampled-token logprob tensors; "
                "native sampling returned none"
            )
        ids = logprobs_tensors.logprob_token_ids
        values = logprobs_tensors.logprobs.clone()
        if selected.numel() != token_ids.numel():
            raise RuntimeError(
                "strict vLLM logp selected output is not aligned with sampled tokens"
            )
        matches = ids == token_ids.unsqueeze(1)
        every_sample_present = matches.any(dim=1).all()
        if every_sample_present.is_cuda:
            torch._assert_async(
                every_sample_present,
                "vLLM logprob result does not contain every sampled token",
            )
        elif not bool(every_sample_present):
            raise RuntimeError("vLLM logprob result does not contain every sampled token")
        # vLLM prepends the sampled token and then appends top-k tokens. When
        # the sample is also in top-k, its API conversion keeps the last
        # duplicate, so every matching column must carry the strict value.
        values = torch.where(matches, selected.unsqueeze(1), values)
        self._last_provenance = {
            **dict(provenance),
            "interface": "vllm.sampler.selected_logprob",
            "operator": self.backend_id,
            "actual_backend": self.backend_id,
            "fallback": False,
            "sampled_token_ids": _tensor_metadata(token_ids),
            "logprobs_shape": list(values.shape),
            "logprob_token_ids_shape": list(ids.shape),
            "strict_selected_logp": _tensor_metadata(selected),
            "native_reference_compared": False,
        }
        if hasattr(logprobs_tensors, "_replace"):
            updated_tensors = logprobs_tensors._replace(logprobs=values)
        else:
            updated_tensors = replace(logprobs_tensors, logprobs=values)
        return replace(result, logprobs_tensors=updated_tensors)

    @staticmethod
    def _extract_strict_local_logits(
        source_logits: torch.Tensor,
        context: Any,
        *,
        replicated_sparse: bool = False,
        complete_vocab: bool = False,
    ) -> tuple[torch.Tensor, int]:
        if source_logits.ndim != 2:
            raise RuntimeError("vLLM sampler logits must be [tokens, vocab]")
        if context.hidden.size(0) != source_logits.size(0):
            raise RuntimeError(
                "strict rollout linear_logp hidden/logits row mismatch: "
                f"{context.hidden.size(0)} != {source_logits.size(0)}"
            )
        if source_logits.size(1) < context.real_vocab_size:
            raise RuntimeError(
                "strict rollout source logits do not cover the real vocabulary: "
                f"{source_logits.size(1)} < {context.real_vocab_size}"
            )
        local_vocab = int(context.lm_head_weight.size(0))
        available = max(
            0,
            min(
                local_vocab,
                source_logits.size(1) - context.vocab_start_index,
            ),
        )
        if complete_vocab:
            # Ascend TP=1 already has all real columns. Do not reconstruct padded logits.
            local_logits = source_logits.clone(memory_format=torch.contiguous_format)
        elif replicated_sparse:
            local_logits = source_logits[:, : context.real_vocab_size].clone(
                memory_format=torch.contiguous_format
            )
        elif available == local_vocab:
            local_logits = source_logits.narrow(
                1,
                context.vocab_start_index,
                local_vocab,
            ).clone(memory_format=torch.contiguous_format)
        else:
            local_logits = source_logits.new_full(
                (source_logits.size(0), local_vocab),
                float("-inf"),
            )
            if available:
                local_logits[:, :available].copy_(
                    source_logits.narrow(
                        1,
                        context.vocab_start_index,
                        available,
                    )
                )
        return local_logits, available

    def _verify_strict_linear_logp_provenance(
        self,
        *,
        top_p_replay: bool = False,
        replicated_sparse: bool = False,
        runtime_platform: str | None = None,
    ) -> Mapping[str, Any]:
        assert self._linear_logp is not None
        strict_provenance = self._linear_logp.provenance
        if runtime_platform is None:
            runtime_platform = "rocm" if torch.version.hip is not None else "cuda"
        if runtime_platform == "npu":
            expected_entrypoints = {"ascend_fused_logp_from_local_logits_tp1"}
        elif runtime_platform == "rocm":
            expected_entrypoints = {
                (
                    "sparse_nucleus_logp_from_local_logits_tp"
                    if top_p_replay
                    else "rocm_vocab_parallel_logp_from_local_logits_tp"
                )
            }
        else:
            expected_entrypoints = {"sm90_deterministic_logp_from_local_logits_tp"}
        if top_p_replay and runtime_platform == "cuda":
            expected_entrypoints.add("sm90_deterministic_top_p_logp_from_local_logits_tp")
        if replicated_sparse:
            expected_entrypoints.add("sparse_nucleus_logp_from_replicated_logits")
        if (
            strict_provenance.get("deterministic_linear_logp") is not True
            or strict_provenance.get("actual_backend") != self._linear_logp.backend_id
            or strict_provenance.get("strict_entrypoint") not in expected_entrypoints
        ):
            raise RuntimeError(
                "strict vLLM rollout linear_logp did not execute the deterministic "
                "linear-logp entry point"
            )
        return strict_provenance

    def _score_prompt_tokens(
        self,
        source_logits: torch.Tensor,
        sampling_metadata: Any,
        target_token_ids: torch.Tensor,
        *,
        rollout_context: Any | None = None,
    ) -> SimpleNamespace:
        if not self._strict_linear_logp or self._linear_logp is None:
            raise RuntimeError("prompt selected logp requires strict linear_logp")
        context = (
            rollout_context if rollout_context is not None else take_rollout_linear_logp_context()
        )
        local_logits, _available = self._extract_strict_local_logits(source_logits, context)
        token_ids = target_token_ids.reshape(-1).to(device=local_logits.device, dtype=torch.long)
        if context.hidden.size(0) != token_ids.numel():
            raise RuntimeError(
                "strict rollout linear_logp hidden/target row mismatch: "
                f"{context.hidden.size(0)} != {token_ids.numel()}"
            )
        prompt_temperature = getattr(sampling_metadata, "temperature", 1.0)
        if prompt_temperature is None:
            prompt_temperature = 1.0
        # Greedy commands (temperature < 1e-5, including 0.0) return before the
        # sampling-side clamp in __call__, so clamp here as well: the shared
        # linear-logp scorer divides logits by temperature and must never see a
        # non-positive value.
        if isinstance(prompt_temperature, torch.Tensor):
            prompt_temperature = torch.where(prompt_temperature < 1e-5, 1.0, prompt_temperature)
        elif prompt_temperature < 1e-5:
            prompt_temperature = 1.0
        selected = self._linear_logp.from_local_logits(
            local_logits,
            token_ids,
            tp_group=context.tp_group,
            vocab_start_index=context.vocab_start_index,
            global_vocab_size=context.global_vocab_size,
            real_vocab_size=context.real_vocab_size,
            temperature=prompt_temperature,
            target="rollout",
            diagnostics_hidden=context.hidden,
            diagnostics_lm_head_weight=context.lm_head_weight,
        )
        strict_provenance = self._verify_strict_linear_logp_provenance()
        provenance = {
            **dict(strict_provenance),
            "interface": "vllm.prompt_logprobs.selected_logprob",
            "operator": self.backend_id,
            "actual_backend": self.backend_id,
            "fallback": False,
            "runtime_platform": _device_name(local_logits),
            "triton_used": torch.version.hip is not None,
            "execution": {
                "role": "vllm_rollout_prompt_linear_logprob",
                "strict_backend": True,
                "sampling_logits_source": "rlkernel_det_gemm_vllm",
                "logits_materialized": True,
                "padded_lm_head_alignment": True,
                "duplicate_lm_head_gemm": False,
                "top_p_replay": False,
            },
            "source_logits_shape": list(source_logits.shape),
            "source_logits_dtype": _dtype_name(source_logits),
        }
        self._last_provenance = provenance
        return SimpleNamespace(
            selected_logprobs=selected,
            provenance=provenance,
            backend_id=self.backend_id,
        )

    def __call__(
        self,
        sampler: Any,
        logits: torch.Tensor,
        sampling_metadata: Any,
        predict_bonus_token: bool = False,
        logprobs_mode_override: Any = None,
        *,
        target_token_ids: torch.Tensor | None = None,
        rollout_context: Any | None = None,
    ) -> Any:
        # Prompt scoring must never invoke the native sampler.
        if target_token_ids is not None:
            _require_nvidia_cuda(logits, "Logp")
            return self._score_prompt_tokens(
                logits, sampling_metadata, target_token_ids, rollout_context=rollout_context
            )
        sampled: list[Any] = []

        def native() -> Any:
            if sampled:
                return sampled[0]
            if self._worker_sampler:
                result = self._native_forward(sampler, logits, sampling_metadata)
            else:
                result = self._native_forward(
                    sampler,
                    logits,
                    sampling_metadata,
                    predict_bonus_token=predict_bonus_token,
                    logprobs_mode_override=logprobs_mode_override,
                )
            sampled.append(result)
            return result

        def run():
            return self._run(sampler, logits, sampling_metadata, logprobs_mode_override, native)

        if self._integration is None:
            return run()
        return self._integration.execute_group(
            OperatorGroup.G4,
            "selected_logp",
            run,
            native,
            backend=self.backend_id,
            provenance_source=self,
        )

    def _validate_before_sampling(
        self,
        source_logits: torch.Tensor,
        context: Any,
        sampling_temperature: Any,
        sampling_metadata: Any,
    ) -> None:
        assert self._linear_logp is not None
        world, rank, tp_group = _vllm_tp_coordinates()
        reason = None
        try:
            if context is None:
                raise ValueError("sampler has no matching hidden/LM-head context")
            if (
                not self._worker_sampler
                and getattr(sampling_metadata, "max_num_logprobs", 0) is None
                and not getattr(sampling_metadata, "logprob_token_ids", None)
            ):
                raise ValueError("selected-token logp requires a sampler logprob request")
            rank, world = self._linear_logp._tp_coordinates(context.tp_group)
            tp_group = context.tp_group
            if source_logits.ndim != 2 or context.hidden.size(0) != source_logits.size(0):
                raise ValueError("strict rollout linear_logp hidden/logits row mismatch")
            if source_logits.size(1) < context.real_vocab_size:
                raise ValueError("strict rollout source logits do not cover the real vocabulary")
            if torch.version.hip is None and source_logits.dtype != torch.bfloat16:
                raise ValueError("strict rollout CUDA logp requires BF16 raw logits")
            self._linear_logp.validate_local_vocab(
                context.lm_head_weight.size(0),
                rank=rank,
                world=world,
                vocab_start_index=context.vocab_start_index,
                global_vocab_size=context.global_vocab_size,
                real_vocab_size=context.real_vocab_size,
            )
            self._linear_logp._temperature_tensor(
                sampling_temperature, rows=source_logits.size(0), device=source_logits.device
            )
        except ValueError as exc:
            reason = str(exc)
        agree_group_preflight(reason, tp_group, world)

    def _score_local_logits(self, *args, **kwargs):
        assert self._linear_logp is not None
        try:
            return self._linear_logp.from_local_logits(*args, **kwargs)
        except (ValueError, NotImplementedError) as exc:
            if self._integration is None:
                raise
            raise UnsupportedGroupPath(str(exc)) from exc

    def _run(
        self,
        sampler: Any,
        logits: torch.Tensor,
        sampling_metadata: Any,
        logprobs_mode_override: Any,
        native: Callable[[], Any],
    ) -> Any:
        # Native sampling owns logits; strict selected-logp preserves its raw
        # local shard before the sampler applies in-place transformations.
        source_logits = logits
        runtime_platform = _require_logp_accelerator(source_logits)
        context = None
        local_logits = None
        sampling_mask = None
        capture_mask = False
        from rl_engine.integrations.engines.rollout.vllm.sampling_support import (
            capture_support,
            supports_capture,
        )

        replicated_sparse = (
            self._strict_linear_logp
            and self._worker_sampler
            and runtime_platform == "rocm"
            and not torch.is_grad_enabled()
            and bool(
                (sampler.sampling_states.top_p.np[sampling_metadata.idx_mapping_np] != 1.0).any()
            )
        )
        sampling_temperature = getattr(sampling_metadata, "temperature", None)
        if sampling_temperature is None:
            sampling_temperature = 1.0
        support_temperature = sampling_temperature
        if runtime_platform in {"cuda", "npu"}:
            # Greedy requests carry temperature 0. Score them at 1.0 so
            # from_local_logits does not reject a non-positive temperature.
            # ROCm keeps the framework temperature and does not launch unused
            # CUDA preprocessing.
            if isinstance(sampling_temperature, torch.Tensor):
                sampling_temperature = torch.where(
                    sampling_temperature < 1e-5, 1.0, sampling_temperature
                )
            elif sampling_temperature < 1e-5:
                sampling_temperature = 1.0
        if self._strict_linear_logp:
            try:
                context = take_rollout_linear_logp_context()
            except RuntimeError:
                if self._integration is None:
                    raise
            if self._integration is not None:
                self._validate_before_sampling(
                    source_logits, context, sampling_temperature, sampling_metadata
                )
            assert context is not None
            if runtime_platform == "npu":
                local_vocab = int(context.lm_head_weight.size(0))
                if context.vocab_start_index != 0 or local_vocab != context.global_vocab_size:
                    raise RuntimeError("strict Ascend LogP requires TP=1 and a complete LM-head")
                if source_logits.size(1) != context.real_vocab_size:
                    raise RuntimeError("Ascend sampler must receive only the real vocabulary")
                _reject_unsupported_npu_sampling(
                    sampling_metadata, vocab_size=context.real_vocab_size
                )
                mode = logprobs_mode_override or getattr(
                    sampler, "logprobs_mode", "processed_logprobs"
                )
                if mode == "raw_logprobs":
                    sampling_temperature = None
                elif mode != "processed_logprobs":
                    raise RuntimeError(f"strict Ascend LogP cannot replace {mode}")
            local_logits, available = self._extract_strict_local_logits(
                source_logits,
                context,
                replicated_sparse=replicated_sparse,
                complete_vocab=runtime_platform == "npu",
            )
            if runtime_platform == "cuda" and (
                getattr(sampling_metadata, "top_p", None) is not None
                or getattr(sampling_metadata, "top_k", None) is not None
            ):
                from rl_engine.ops.sampling.policy import sampling_keep_mask

                capture_mask = (
                    not self._worker_sampler
                    and bool(getattr(sampling_metadata, "all_random", False))
                    and getattr(sampler, "logprobs_mode", None) == "processed_logprobs"
                    and logprobs_mode_override is None
                    and supports_capture(sampler)
                )
                if not capture_mask:
                    complete_mask = sampling_keep_mask(
                        source_logits[:, : context.real_vocab_size],
                        temperature=support_temperature,
                        top_p=getattr(sampling_metadata, "top_p", None),
                        top_k=getattr(sampling_metadata, "top_k", None),
                    )
                    sampling_mask = torch.zeros_like(local_logits, dtype=torch.bool)
                    sampling_mask[:, :available] = complete_mask[
                        :, context.vocab_start_index : context.vocab_start_index + available
                    ]
        with capture_support(capture_mask) as support:
            result = native()
        if capture_mask:
            assert context is not None and local_logits is not None
            complete_mask = support.get("mask")
            if complete_mask is None or complete_mask.shape != source_logits.shape:
                raise RuntimeError("native sampler did not expose its complete vocabulary support")
            sampling_mask = torch.zeros_like(local_logits, dtype=torch.bool)
            sampling_mask[:, :available] = complete_mask[
                :, context.vocab_start_index : context.vocab_start_index + available
            ]
        logprobs_tensors = getattr(result, "logprobs_tensors", None)
        if logprobs_tensors is None:
            raise RuntimeError(
                "strict vLLM Logp requires sampled-token logprob tensors; "
                "native sampling returned none"
            )
        token_ids = result.sampled_token_ids.reshape(-1).to(torch.long)

        if self._strict_linear_logp:
            assert context is not None and local_logits is not None
            if context.hidden.size(0) != token_ids.numel():
                raise RuntimeError(
                    "strict rollout linear_logp hidden/sample row mismatch: "
                    f"{context.hidden.size(0)} != {token_ids.numel()}"
                )
            assert self._linear_logp is not None
            if runtime_platform == "npu":
                selected = self._linear_logp.from_local_logits(
                    local_logits,
                    token_ids,
                    tp_group=context.tp_group,
                    vocab_start_index=context.vocab_start_index,
                    global_vocab_size=context.real_vocab_size,
                    real_vocab_size=context.real_vocab_size,
                    temperature=sampling_temperature,
                    target="rollout",
                    diagnostics_hidden=context.hidden,
                    diagnostics_lm_head_weight=context.lm_head_weight,
                )
                top_p_replay = False
            elif getattr(torch.version, "hip", None) is not None:
                top_p_replay = False
                if self._worker_sampler:
                    # The GPU worker passes InputBatch, with sampling parameters
                    # stored separately and indexed by the active request mapping.
                    top_p_values = sampler.sampling_states.top_p.np[
                        sampling_metadata.idx_mapping_np
                    ]
                    has_top_p = bool((top_p_values != 1.0).any())
                else:
                    top_p_values = getattr(sampling_metadata, "top_p", None)
                    has_top_p = top_p_values is not None and bool((top_p_values != 1.0).any())
                if has_top_p:
                    # Native vLLM has already applied temperature/top-p before it
                    # builds LogprobsTensors.  Reconstruct the exact finite nucleus
                    # on each TP shard so the strict replacement keeps processed
                    # logprob semantics instead of accidentally substituting a
                    # full-vocabulary selected logprob.
                    replay_ids = logprobs_tensors.logprob_token_ids
                    replay_values = logprobs_tensors.logprobs
                    if replay_ids.shape != replay_values.shape:
                        raise RuntimeError(
                            "vLLM top-p replay ids and logprobs must have matching shapes"
                        )
                    if replay_ids.size(0) != local_logits.size(0):
                        raise RuntimeError(
                            "vLLM top-p replay rows are not aligned with strict local logits"
                        )
                    top_p_replay = True
                if top_p_replay:
                    nucleus_ids = torch.where(
                        torch.isfinite(replay_values),
                        replay_ids,
                        torch.full_like(replay_ids, -1),
                    )
                    if replicated_sparse:
                        selected = self._linear_logp.from_replicated_logits_sparse_nucleus(
                            local_logits,
                            token_ids,
                            nucleus_ids,
                            real_vocab_size=context.real_vocab_size,
                            tp_group=context.tp_group,
                            temperature=float(os.getenv("RL_KERNEL_VLLM_TEMPERATURE", "1.0")),
                        )
                    else:
                        selected = self._linear_logp.from_local_logits_sparse_nucleus(
                            local_logits,
                            token_ids,
                            nucleus_ids,
                            tp_group=context.tp_group,
                            vocab_start_index=context.vocab_start_index,
                            global_vocab_size=context.global_vocab_size,
                            real_vocab_size=context.real_vocab_size,
                            temperature=float(os.getenv("RL_KERNEL_VLLM_TEMPERATURE", "1.0")),
                            target="rollout",
                        )
                else:
                    selected = self._score_local_logits(
                        local_logits,
                        token_ids,
                        tp_group=context.tp_group,
                        vocab_start_index=context.vocab_start_index,
                        global_vocab_size=context.global_vocab_size,
                        real_vocab_size=context.real_vocab_size,
                        temperature=float(os.getenv("RL_KERNEL_VLLM_TEMPERATURE", "1.0")),
                        target="rollout",
                        diagnostics_hidden=context.hidden,
                        diagnostics_lm_head_weight=context.lm_head_weight,
                    )
            else:
                # Score the complete support; API top-logprob truncation is irrelevant.
                top_p_replay = sampling_mask is not None
                if sampling_mask is not None:
                    local_logits = local_logits.masked_fill(~sampling_mask, float("-inf"))
                selected = self._score_local_logits(
                    local_logits,
                    token_ids,
                    tp_group=context.tp_group,
                    vocab_start_index=context.vocab_start_index,
                    global_vocab_size=context.global_vocab_size,
                    real_vocab_size=context.real_vocab_size,
                    temperature=sampling_temperature,
                    target="rollout",
                    diagnostics_hidden=context.hidden,
                    diagnostics_lm_head_weight=context.lm_head_weight,
                )
            strict_provenance = self._verify_strict_linear_logp_provenance(
                top_p_replay=top_p_replay,
                replicated_sparse=replicated_sparse,
                runtime_platform=runtime_platform,
            )
            provenance = {
                **dict(strict_provenance),
                "runtime_platform": _device_name(local_logits),
                "triton_used": runtime_platform == "rocm",
                "execution": {
                    "role": "vllm_rollout_linear_logprob",
                    "strict_backend": True,
                    "sampling_logits_source": "rlkernel_det_gemm_vllm",
                    "logits_materialized": True,
                    "padded_lm_head_alignment": True,
                    "duplicate_lm_head_gemm": False,
                    "top_p_replay": top_p_replay,
                    **({"logprobs_mode": mode} if runtime_platform == "npu" else {}),
                },
                "source_logits_shape": list(source_logits.shape),
                "source_logits_dtype": _dtype_name(source_logits),
            }
            output = self._replace_sampled_value(
                result,
                token_ids=token_ids,
                selected=selected,
                provenance=provenance,
            )
            if self._integration is not None and self._integration.plan.group_enabled(
                OperatorGroup.G5
            ):
                _, world = self._linear_logp._tp_coordinates(context.tp_group)
                self._integration.record_collective_execution(
                    "logp_collective",
                    tp_world=world,
                    cp_world=_vllm_cp_world(),
                    backend="rlkernel.logp.vocab_collective.v1" if world > 1 else "none",
                )
            return output

        if source_logits.ndim != 2:
            raise RuntimeError("vLLM sampler logits must be [tokens, vocab]")
        if source_logits.size(1) % DEFAULT_NUM_VOCAB_TILES:
            raise RuntimeError(
                "strict vLLM logp requires the padded vocabulary to be divisible by "
                f"{DEFAULT_NUM_VOCAB_TILES}"
            )
        contract = _full_vocab_contract(source_logits)
        from rl_engine.runtime.registry import kernel_registry

        dispatch = kernel_registry.get_logprob_op(contract, requested_backend=self.backend_id)
        if (
            dispatch.provenance["actual_backend"] != self.backend_id
            or dispatch.provenance["fallback"]
        ):
            raise RuntimeError("strict vLLM Logp dispatch changed backend")
        selected, _lse = dispatch.op(
            source_logits,
            token_ids,
            contract=contract,
            num_vocab_tiles=DEFAULT_NUM_VOCAB_TILES,
            deterministic=True,
        )
        real_vocab_env = _optional_env_int("RL_KERNEL_VLLM_REAL_VOCAB_SIZE")
        padded_vocab_env = _optional_env_int("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE")
        masked_vocab_diagnostic: dict[str, Any] = {
            "env_real_vocab_size": real_vocab_env,
            "env_padded_vocab_size": padded_vocab_env,
            "status": (
                "not_requested"
                if real_vocab_env is None and padded_vocab_env is None
                else "skipped"
            ),
        }
        diagnostic_contract = _diagnostic_vocab_contract(
            source_logits,
            real_vocab_size=real_vocab_env,
            padded_vocab_size=padded_vocab_env,
        )
        if diagnostic_contract is not None:
            try:
                diagnostic_dispatch = kernel_registry.get_logprob_op(
                    diagnostic_contract, requested_backend=self.backend_id
                )
                masked_selected, _masked_lse = diagnostic_dispatch.op(
                    source_logits,
                    token_ids,
                    contract=diagnostic_contract,
                    num_vocab_tiles=DEFAULT_NUM_VOCAB_TILES,
                    deterministic=True,
                )
                masked_vocab_diagnostic.update(
                    {
                        "status": "computed_not_applied",
                        "contract_real_vocab_size": diagnostic_contract.sharding.real_vocab_size,
                        "contract_padded_vocab_size": (
                            diagnostic_contract.sharding.padded_vocab_size
                        ),
                        "selected_stats": _tensor_debug_stats(masked_selected),
                        "diff_vs_native_selected": _diff_debug_stats(
                            masked_selected,
                            logprobs_tensors.logprobs[
                                torch.arange(
                                    logprobs_tensors.logprobs.size(0),
                                    device=logprobs_tensors.logprobs.device,
                                ),
                                (logprobs_tensors.logprob_token_ids == token_ids.unsqueeze(1))
                                .to(torch.int64)
                                .argmax(dim=1),
                            ],
                        ),
                        "diff_vs_current_rlkernel_selected": _diff_debug_stats(
                            masked_selected, selected
                        ),
                    }
                )
            except Exception as exc:  # pragma: no cover - diagnostic only
                masked_vocab_diagnostic.update(
                    {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                )
        elif real_vocab_env is not None or padded_vocab_env is not None:
            masked_vocab_diagnostic.update(
                {
                    "source_logits_vocab_width": int(source_logits.size(1)),
                    "reason": (
                        "env metadata must be positive, real<=padded, and "
                        "padded_vocab_size must match vLLM logits width"
                    ),
                }
            )

        provenance = {
            **dict(dispatch.provenance),
            "runtime_platform": _device_name(source_logits),
            "triton_used": torch.version.hip is not None,
            "source_logits_shape": list(source_logits.shape),
            "source_logits_dtype": _dtype_name(source_logits),
            "contract_real_vocab_size": contract.sharding.real_vocab_size,
            "contract_padded_vocab_size": contract.sharding.padded_vocab_size,
            "masked_vocab_diagnostic": masked_vocab_diagnostic,
        }
        return self._replace_sampled_value(
            result,
            token_ids=token_ids,
            selected=selected,
            provenance=provenance,
        )
