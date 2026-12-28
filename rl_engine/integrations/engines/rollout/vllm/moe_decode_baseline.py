# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ordinary MoE decode baseline for vLLM-Ascend rollout (#563 task 47).

Provides the non-speculative, non-P/D ordinary decode baseline built on top of
task 38's vLLM-Ascend MoE integration:
- Fixed generation settings and fail-closed guards (no speculation, no P/D
  disaggregation, TP=1/EP=1 until tasks 23-26 land, explicit graph mode).
- Paged KV cache step validation and exact dense gather (never reading past
  ``actual_seq_lens`` into padded graph upper-bound slots).
- Projection execution counter that attests real ``qkv`` / ``o_proj`` /
  ``lm_head`` strict GEMM calls rather than relying solely on module markers.
- Multi-step prefill + ordinary decode runner producing structured token,
  target-logprob, cache-position, timing, throughput, and memory records.
- Bitwise trace comparator (FP32 byte-exact, including signed zero) and
  dense-prefix recomputation verifier.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any

import torch

from rl_engine.integrations.engines.rollout.vllm.adapter import (
    VllmIntegration,
    run_best_effort_cleanup,
)
from rl_engine.integrations.engines.rollout.vllm.moe import (
    STRICT_PROJECTION_MARKER,
    assert_qwen_moe_rollout_hooks_active,
)
from rl_engine.runtime.plan import Implementation, IntegrationPlan

BASELINE_SCHEMA_VERSION = "ascend-ordinary-moe-decode-baseline-v1"
_SUPPORTED_GRAPH_MODES = frozenset({"eager", "acl_graph_static_pad"})


@dataclass(frozen=True)
class OrdinaryMoEDecodeConfig:
    """Fixed generation and topology settings for the ordinary decode baseline."""

    model_id: str
    max_new_tokens: int
    block_size: int = 16
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    seed: int = 0
    tp_world_size: int = 1
    ep_world_size: int = 1
    graph_mode: str = "eager"
    speculative_decoding: bool = False
    pd_disaggregation: bool = False
    allow_unbound_linear_attention: bool = False

    def __post_init__(self) -> None:
        if not self.model_id or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(f"temperature must be finite and >= 0.0, got {self.temperature}")
        if not math.isfinite(self.top_p) or not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.top_k < -1 or self.top_k == 0:
            raise ValueError(f"top_k must be -1 (disabled) or >= 1, got {self.top_k}")
        if self.speculative_decoding:
            raise ValueError(
                "ordinary MoE decode baseline must keep speculative_decoding=False"
            )
        if self.pd_disaggregation:
            raise ValueError(
                "ordinary MoE decode baseline must keep pd_disaggregation=False"
            )
        if not isinstance(self.allow_unbound_linear_attention, bool):
            raise TypeError(
                "allow_unbound_linear_attention must be a bool, "
                f"got {type(self.allow_unbound_linear_attention).__name__}"
            )
        if self.tp_world_size != 1 or self.ep_world_size != 1:
            raise RuntimeError(
                "ordinary Ascend MoE decode baseline currently requires TP=1 and EP=1, "
                f"got TP={self.tp_world_size} EP={self.ep_world_size}"
            )
        if self.graph_mode not in _SUPPORTED_GRAPH_MODES:
            raise ValueError(
                f"unsupported graph_mode {self.graph_mode!r}; "
                f"expected one of {sorted(_SUPPORTED_GRAPH_MODES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "max_new_tokens": self.max_new_tokens,
            "block_size": self.block_size,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "seed": self.seed,
            "tp_world_size": self.tp_world_size,
            "ep_world_size": self.ep_world_size,
            "graph_mode": self.graph_mode,
            "speculative_decoding": self.speculative_decoding,
            "pd_disaggregation": self.pd_disaggregation,
            "allow_unbound_linear_attention": self.allow_unbound_linear_attention,
        }


@dataclass(frozen=True)
class PagedKVStepState:
    """Host-validated paged KV schedule for one prefill or decode step."""

    phase: str
    block_tables: torch.Tensor
    actual_seq_lens: tuple[int, ...]
    query_lens: tuple[int, ...]
    cache_positions: tuple[int, ...]
    block_size: int
    num_blocks: int
    padded_seq_len_upper_bound: tuple[int, ...] | None = None
    request_ids: tuple[str, ...] = ()
    slot_mapping: tuple[int, ...] | None = None
    kv_cache_group_id: int | None = None
    attention_group_name: str | None = None


@dataclass(frozen=True)
class WorkerKVStepTrace:
    """Per-step KV metadata and synchronized timing captured inside a vLLM worker."""

    step_index: int
    request_ids: tuple[str, ...]
    kv_state: PagedKVStepState
    step_time_ms: float
    timing_synchronized: bool = False


@dataclass(frozen=True)
class WorkerMemorySnapshot:
    """Peak device memory reported from the process executing the model."""

    peak_memory_bytes: int | None
    memory_source: str
    device_verified: bool
    memory_reset_before_run: bool = False
    worker_pid: int | None = None


@dataclass(frozen=True)
class DecodeStepOutput:
    """Per-step output produced by the decode engine or model adapter."""

    token_ids: tuple[int, ...]
    target_logprobs: tuple[float, ...]
    kv_state: PagedKVStepState


@dataclass(frozen=True)
class DecodeStepRecord:
    """Recorded metrics and outputs for one prefill or ordinary decode step."""

    step_index: int
    phase: str
    token_ids: tuple[int, ...]
    target_logprobs: tuple[float, ...]
    cache_positions: tuple[int, ...]
    actual_seq_lens: tuple[int, ...]
    step_time_ms: float
    request_ids: tuple[str, ...] = ()
    worker_request_ids: tuple[str, ...] = ()
    query_lens: tuple[int, ...] = ()
    kv_cache_group_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "phase": self.phase,
            "request_ids": list(self.request_ids),
            "worker_request_ids": list(self.worker_request_ids),
            "token_ids": list(self.token_ids),
            "target_logprobs": list(self.target_logprobs),
            "query_lens": list(self.query_lens),
            "cache_positions": list(self.cache_positions),
            "actual_seq_lens": list(self.actual_seq_lens),
            "kv_cache_group_id": self.kv_cache_group_id,
            "step_time_ms": self.step_time_ms,
        }


@dataclass(frozen=True)
class BaselinePerformanceRecord:
    """Timing, throughput, and peak memory summary for the baseline run."""

    prefill_time_ms: float
    decode_time_ms: float
    total_time_ms: float
    prefill_tokens: int
    decode_tokens: int
    prefill_tokens_per_s: float
    decode_tokens_per_s: float
    peak_memory_bytes: int | None
    memory_source: str
    device_verified: bool
    timing_synchronized: bool = False
    memory_reset_before_run: bool = False
    worker_pid: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefill_time_ms": self.prefill_time_ms,
            "decode_time_ms": self.decode_time_ms,
            "total_time_ms": self.total_time_ms,
            "prefill_tokens": self.prefill_tokens,
            "decode_tokens": self.decode_tokens,
            "prefill_tokens_per_s": self.prefill_tokens_per_s,
            "decode_tokens_per_s": self.decode_tokens_per_s,
            "peak_memory_bytes": self.peak_memory_bytes,
            "memory_source": self.memory_source,
            "device_verified": self.device_verified,
            "timing_synchronized": self.timing_synchronized,
            "memory_reset_before_run": self.memory_reset_before_run,
            "worker_pid": self.worker_pid,
        }


@dataclass(frozen=True)
class OrdinaryMoEDecodeBaselineReport:
    """Complete acceptance artifact for task 47 ordinary MoE decode baseline."""

    schema_version: str
    config: OrdinaryMoEDecodeConfig
    prompt_lengths: tuple[int, ...]
    generated_token_ids: tuple[tuple[int, ...], ...]
    target_logprobs: tuple[tuple[float, ...], ...]
    steps: tuple[DecodeStepRecord, ...]
    performance: BaselinePerformanceRecord
    projection_counts: Mapping[str, int] = field(default_factory=dict)
    hook_summary: Mapping[str, Any] = field(default_factory=dict)
    operator_routing: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    request_ids: tuple[str, ...] = ()
    worker_request_ids: tuple[str, ...] = ()
    kv_cache_group_id: int | None = None
    attention_group_summary: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "config": self.config.to_dict(),
            "request_ids": list(self.request_ids),
            "worker_request_ids": list(self.worker_request_ids),
            "kv_cache_group_id": self.kv_cache_group_id,
            "attention_group_summary": dict(self.attention_group_summary),
            "prompt_lengths": list(self.prompt_lengths),
            "generated_token_ids": [list(seq) for seq in self.generated_token_ids],
            "target_logprobs": [list(seq) for seq in self.target_logprobs],
            "steps": [step.to_dict() for step in self.steps],
            "performance": self.performance.to_dict(),
            "projection_counts": dict(self.projection_counts),
            "hook_summary": dict(self.hook_summary),
            "operator_routing": {k: dict(v) for k, v in self.operator_routing.items()},
        }


class ProjectionExecutionCounter:
    """Track real strict GEMM calls for ``qkv``, ``o_proj``, and ``lm_head``.

    Wrapping ``det_gemm`` or recording from a projection hook directly proves
    that marked projections executed through the deterministic GEMM rather than
    silently falling back to native linear layers.
    """

    def __init__(self) -> None:
        self._counts: dict[str, int] = {"qkv": 0, "o_proj": 0, "lm_head": 0}

    def record(self, role: str) -> None:
        if role not in self._counts:
            raise ValueError(f"unknown projection role {role!r}")
        self._counts[role] += 1

    def record_layer(self, layer: Any) -> str | None:
        marker = getattr(layer, STRICT_PROJECTION_MARKER, None)
        if marker in self._counts:
            self._counts[marker] += 1
            return str(marker)
        return None

    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def assert_executed(
        self,
        *,
        require_qkv: bool = True,
        require_o_proj: bool = True,
        require_lm_head: bool = True,
    ) -> dict[str, int]:
        missing: list[str] = []
        if require_qkv and self._counts["qkv"] <= 0:
            missing.append("qkv")
        if require_o_proj and self._counts["o_proj"] <= 0:
            missing.append("o_proj")
        if require_lm_head and self._counts["lm_head"] <= 0:
            missing.append("lm_head")
        if missing:
            raise RuntimeError(
                "strict projection GEMM recorded zero executions for: " + ", ".join(missing)
            )
        return self.counts()


def validate_paged_kv_step(
    state: PagedKVStepState,
    *,
    expected_prev_seq_lens: Sequence[int],
    expected_query_lens: Sequence[int] | None = None,
    expected_request_ids: Sequence[str] | None = None,
    graph_mode: str = "eager",
) -> None:
    """Validate paged KV block tables, cache positions, and slot uniqueness.

    Allows read-only prefix sharing across requests in historical slots
    ``[0, prev_len)``, while forbidding any new write ``[prev_len, actual_len)``
    from colliding with another new write or overwriting any live history slot.
    """

    if state.phase not in {"prefill", "decode"}:
        raise ValueError(f"unsupported KV phase {state.phase!r}")
    if state.block_size < 1 or state.num_blocks < 1:
        raise ValueError(
            f"invalid KV geometry block_size={state.block_size} num_blocks={state.num_blocks}"
        )
    batch_size = len(expected_prev_seq_lens)
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if (
        len(state.actual_seq_lens) != batch_size
        or len(state.query_lens) != batch_size
        or len(state.cache_positions) != batch_size
    ):
        raise ValueError("paged KV metadata lengths do not match batch size")
    if expected_query_lens is not None and len(expected_query_lens) != batch_size:
        raise ValueError("expected_query_lens length does not match batch size")
    if state.request_ids:
        if len(state.request_ids) != batch_size:
            raise ValueError("paged KV request_ids length does not match batch size")
        if any(not rid for rid in state.request_ids):
            raise ValueError("paged KV request_ids must be non-empty strings")
        if len(set(state.request_ids)) != batch_size:
            raise ValueError(f"duplicate request_id in KV step: {state.request_ids!r}")
    if expected_request_ids is not None:
        expected_ids = tuple(str(r) for r in expected_request_ids)
        if len(expected_ids) != batch_size:
            raise ValueError("expected_request_ids length does not match batch size")
        if tuple(state.request_ids) != expected_ids:
            raise RuntimeError(
                f"request_id mismatch across steps: got {state.request_ids!r}, "
                f"expected {expected_ids!r}"
            )
    if state.block_tables.ndim != 2 or int(state.block_tables.size(0)) < batch_size:
        raise ValueError(
            f"block_tables must be 2-D [B, max_pages], got {tuple(state.block_tables.shape)}"
        )
    if state.padded_seq_len_upper_bound is not None:
        if len(state.padded_seq_len_upper_bound) != batch_size:
            raise ValueError("padded_seq_len_upper_bound length does not match batch size")
        for req_idx, (actual, upper) in enumerate(
            zip(state.actual_seq_lens, state.padded_seq_len_upper_bound, strict=True)
        ):
            if upper < actual:
                raise ValueError(
                    f"request {req_idx} padded_seq_len_upper_bound={upper} < "
                    f"actual_seq_len={actual}"
                )
            if graph_mode == "acl_graph_static_pad" and upper > actual:
                # Guard against PR #892's upper-bound gather hazard: static pad
                # is only safe if callers gather using actual_seq_lens, never upper.
                pass

    max_pages = int(state.block_tables.size(1))
    per_req_pages: list[list[int]] = []
    live_history_slots: set[int] = set()

    for req_idx in range(batch_size):
        prev_len = int(expected_prev_seq_lens[req_idx])
        q_len = int(state.query_lens[req_idx])
        actual_len = int(state.actual_seq_lens[req_idx])
        cache_pos = int(state.cache_positions[req_idx])

        if expected_query_lens is not None and q_len != int(expected_query_lens[req_idx]):
            raise ValueError(
                f"request {req_idx} query_len={q_len} != expected input length "
                f"{int(expected_query_lens[req_idx])}"
            )
        if state.phase == "prefill":
            if prev_len != 0:
                raise ValueError(f"prefill request {req_idx} expected prev_len=0, got {prev_len}")
            if q_len < 1:
                raise ValueError(f"prefill request {req_idx} query_len must be >= 1, got {q_len}")
            if cache_pos != q_len - 1:
                raise ValueError(
                    f"prefill request {req_idx} expected last cache_position={q_len - 1}, "
                    f"got {cache_pos}"
                )
        else:
            if q_len != 1:
                raise ValueError(
                    f"ordinary decode requires query_len=1 per request, got {q_len} "
                    f"for request {req_idx}"
                )
            if cache_pos != prev_len:
                raise ValueError(
                    f"decode request {req_idx} cache_position={cache_pos} != "
                    f"expected prev_seq_len={prev_len}"
                )
        if actual_len != prev_len + q_len:
            raise ValueError(
                f"request {req_idx} actual_seq_len={actual_len} != prev_len({prev_len}) + "
                f"query_len({q_len})"
            )

        num_pages = (actual_len + state.block_size - 1) // state.block_size
        if num_pages > max_pages:
            raise ValueError(
                f"request {req_idx} needs {num_pages} KV pages, "
                f"block_tables width is only {max_pages}"
            )
        pages = [int(state.block_tables[req_idx, p].item()) for p in range(num_pages)]
        for p_idx, page_id in enumerate(pages):
            if page_id < 0 or page_id >= state.num_blocks:
                raise ValueError(
                    f"request {req_idx} page[{p_idx}]={page_id} "
                    f"out of range [0, {state.num_blocks})"
                )
        per_req_pages.append(pages)
        # Collect all live historical slots; read-only prefix sharing across
        # requests is allowed, so duplicates inside live_history_slots are valid.
        for pos in range(0, prev_len):
            page_id = pages[pos // state.block_size]
            live_history_slots.add(page_id * state.block_size + (pos % state.block_size))

    total_new_tokens = sum(int(q) for q in state.query_lens)
    if state.slot_mapping is not None and len(state.slot_mapping) < total_new_tokens:
        raise ValueError(
            f"paged KV slot_mapping length {len(state.slot_mapping)} < "
            f"total scheduled tokens {total_new_tokens}"
        )

    used_new_slots: set[int] = set()
    slot_cursor = 0
    for req_idx in range(batch_size):
        prev_len = int(expected_prev_seq_lens[req_idx])
        actual_len = int(state.actual_seq_lens[req_idx])
        pages = per_req_pages[req_idx]
        for pos in range(prev_len, actual_len):
            page_id = pages[pos // state.block_size]
            phys_slot = page_id * state.block_size + (pos % state.block_size)
            if state.slot_mapping is not None:
                actual_slot = int(state.slot_mapping[slot_cursor])
                if actual_slot != phys_slot:
                    raise RuntimeError(
                        f"paged KV slot_mapping mismatch for request {req_idx} "
                        f"logical pos {pos}: got {actual_slot}, expected {phys_slot}"
                    )
            slot_cursor += 1
            if phys_slot in live_history_slots:
                raise RuntimeError(
                    f"paged KV write overwrites live history slot {phys_slot} "
                    f"(request {req_idx}, logical pos {pos})"
                )
            if phys_slot in used_new_slots:
                raise RuntimeError(
                    f"paged KV slot collision at physical slot {phys_slot} "
                    f"(request {req_idx}, logical pos {pos})"
                )
            used_new_slots.add(phys_slot)


def gather_paged_kv_exact(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    *,
    actual_seq_len: int,
    use_bnsd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather exactly ``actual_seq_len`` tokens from paged KV into ``[Hkv, S, D]``.

    Never reads beyond ``actual_seq_len`` (e.g. into graph-padded upper-bound
    slots), preventing dirty KV contamination.
    """

    if actual_seq_len < 1:
        raise ValueError(f"actual_seq_len must be >= 1, got {actual_seq_len}")
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            f"KV caches must be 4-D, got K={tuple(key_cache.shape)} V={tuple(value_cache.shape)}"
        )
    if key_cache.shape != value_cache.shape:
        raise ValueError("key_cache and value_cache must share identical shape")
    num_blocks = int(key_cache.size(0))
    block_size = int(key_cache.size(2) if use_bnsd else key_cache.size(1))
    num_pages = (actual_seq_len + block_size - 1) // block_size
    if int(block_table_row.numel()) < num_pages:
        raise ValueError(
            f"block_table_row has {int(block_table_row.numel())} pages, need {num_pages}"
        )
    pages = block_table_row[:num_pages].to(dtype=torch.long)
    if int(pages.min().item()) < 0 or int(pages.max().item()) >= num_blocks:
        raise ValueError("block_table_row contains out-of-range physical page index")

    if use_bnsd:
        # [blocks, Hkv, block_size, D] -> [Hkv, num_pages * block_size, D]
        hkv = int(key_cache.size(1))
        head_dim = int(key_cache.size(3))
        k = key_cache.index_select(0, pages).permute(1, 0, 2, 3).reshape(hkv, -1, head_dim)
        v = value_cache.index_select(0, pages).permute(1, 0, 2, 3).reshape(hkv, -1, head_dim)
    else:
        # [blocks, block_size, Hkv, D] -> [Hkv, num_pages * block_size, D]
        hkv = int(key_cache.size(2))
        head_dim = int(key_cache.size(3))
        k = key_cache.index_select(0, pages).reshape(-1, hkv, head_dim).permute(1, 0, 2)
        v = value_cache.index_select(0, pages).reshape(-1, hkv, head_dim).permute(1, 0, 2)
    return k[:, :actual_seq_len].contiguous(), v[:, :actual_seq_len].contiguous()


def _fp32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def compare_decode_reports_bitwise(
    report_a: OrdinaryMoEDecodeBaselineReport,
    report_b: OrdinaryMoEDecodeBaselineReport,
) -> dict[str, Any]:
    """Compare two baseline decode reports for exact token, position, and FP32 bit equality."""

    if len(report_a.steps) != len(report_b.steps):
        return {
            "passed": False,
            "first_mismatch": {
                "field": "num_steps",
                "a": len(report_a.steps),
                "b": len(report_b.steps),
            },
        }
    for step_idx, (sa, sb) in enumerate(zip(report_a.steps, report_b.steps, strict=True)):
        if sa.phase != sb.phase:
            return {
                "passed": False,
                "first_mismatch": {
                    "step": step_idx,
                    "field": "phase",
                    "a": sa.phase,
                    "b": sb.phase,
                },
            }
        if sa.token_ids != sb.token_ids:
            req_idx = next(
                i
                for i, (ta, tb) in enumerate(zip(sa.token_ids, sb.token_ids, strict=True))
                if ta != tb
            )
            return {
                "passed": False,
                "first_mismatch": {
                    "step": step_idx,
                    "request": req_idx,
                    "field": "token_id",
                    "a": sa.token_ids[req_idx],
                    "b": sb.token_ids[req_idx],
                },
            }
        if sa.cache_positions != sb.cache_positions:
            req_idx = next(
                i
                for i, (pa, pb) in enumerate(
                    zip(sa.cache_positions, sb.cache_positions, strict=True)
                )
                if pa != pb
            )
            return {
                "passed": False,
                "first_mismatch": {
                    "step": step_idx,
                    "request": req_idx,
                    "field": "cache_position",
                    "a": sa.cache_positions[req_idx],
                    "b": sb.cache_positions[req_idx],
                },
            }
        for req_idx, (la, lb) in enumerate(
            zip(sa.target_logprobs, sb.target_logprobs, strict=True)
        ):
            if _fp32_bits(la) != _fp32_bits(lb):
                return {
                    "passed": False,
                    "first_mismatch": {
                        "step": step_idx,
                        "request": req_idx,
                        "field": "target_logprob_fp32_bits",
                        "a": la,
                        "b": lb,
                        "a_bits": hex(_fp32_bits(la)),
                        "b_bits": hex(_fp32_bits(lb)),
                    },
                }
    return {"passed": True, "checked_steps": len(report_a.steps), "first_mismatch": None}


def verify_decode_against_dense_reference(
    report: OrdinaryMoEDecodeBaselineReport,
    dense_recompute_logprobs: Sequence[Sequence[float]],
    *,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Compare paged ordinary-decode logprobs against full-sequence dense recomputation.

    With ``atol=0.0`` (default), enforces exact FP32 bit equality per token.
    """

    batch_size = len(report.generated_token_ids)
    if len(dense_recompute_logprobs) != batch_size:
        raise ValueError(
            f"dense_recompute_logprobs batch size {len(dense_recompute_logprobs)} != {batch_size}"
        )
    max_abs_err = 0.0
    for req_idx in range(batch_size):
        cand = report.target_logprobs[req_idx]
        ref = tuple(float(v) for v in dense_recompute_logprobs[req_idx])
        if len(ref) != len(cand):
            raise ValueError(
                f"request {req_idx} dense logprob count {len(ref)} != generated count {len(cand)}"
            )
        for step_idx, (c_val, r_val) in enumerate(zip(cand, ref, strict=True)):
            err = abs(c_val - r_val)
            if err > max_abs_err:
                max_abs_err = err
            if atol == 0.0:
                if _fp32_bits(c_val) != _fp32_bits(r_val):
                    return {
                        "passed": False,
                        "max_abs_error": max_abs_err,
                        "first_mismatch": {
                            "request": req_idx,
                            "step": step_idx,
                            "decode_logprob": c_val,
                            "dense_logprob": r_val,
                        },
                    }
            elif err > atol:
                return {
                    "passed": False,
                    "max_abs_error": max_abs_err,
                    "first_mismatch": {
                        "request": req_idx,
                        "step": step_idx,
                        "decode_logprob": c_val,
                        "dense_logprob": r_val,
                        "abs_error": err,
                    },
                }
    return {"passed": True, "max_abs_error": max_abs_err, "first_mismatch": None}


def _is_npu_tensor_like(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return obj.device.type == "npu"
    dev = getattr(obj, "device", None)
    return getattr(dev, "type", None) == "npu" and hasattr(obj, "shape")


def _model_has_in_process_npu_tensors(model: Any | None) -> bool:
    """Return True iff ``model`` exposes at least one NPU tensor in this process."""

    if model is None:
        return False
    seen: set[int] = set()
    stack: list[Any] = [model]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        for attr_name in ("parameters", "buffers"):
            accessor = getattr(cur, attr_name, None)
            if callable(accessor):
                try:
                    for tensor in accessor():
                        if _is_npu_tensor_like(tensor):
                            return True
                except Exception:
                    pass
        modules_fn = getattr(cur, "modules", None)
        if callable(modules_fn):
            try:
                for mod in modules_fn():
                    for field_name in ("weight", "bias", "w13_weight", "w2_weight"):
                        candidate = getattr(mod, field_name, None)
                        if _is_npu_tensor_like(candidate):
                            return True
            except Exception:
                pass
        for child_name in ("language_model", "model", "lm_head"):
            child = getattr(cur, child_name, None)
            if child is not None and id(child) not in seen:
                stack.append(child)
    return False


def _default_device_hooks(
    model: Any | None = None,
) -> tuple[
    Callable[[], None] | None,
    Callable[[], None] | None,
    Callable[[], tuple[int | None, str, bool]],
]:
    """Return default in-process NPU hooks only when ``model`` is verified in-process.

    When the model runs in a separate worker process (or ``model`` is not
    verified to hold in-process NPU tensors), reading ``torch.npu`` from the
    driver process would measure the driver rather than the model worker. In
    that case we refuse to mark ``device_verified=True`` and leave peak memory
    unverified unless a worker memory probe supplies it.
    """

    npu = getattr(torch, "npu", None)
    is_npu_avail = getattr(npu, "is_available", None)
    if callable(is_npu_avail):
        try:
            if bool(is_npu_avail()):
                if not _model_has_in_process_npu_tensors(model):
                    return None, None, lambda: (None, "driver_process_unverified", False)
                sync_fn = getattr(npu, "synchronize", None)
                reset_fn = getattr(npu, "reset_peak_memory_stats", None)
                return (
                    sync_fn if callable(sync_fn) else None,
                    reset_fn if callable(reset_fn) else None,
                    lambda: (
                        int(npu.max_memory_allocated()),
                        "in_process.torch.npu.max_memory_allocated",
                        True,
                    ),
                )
        except Exception:
            pass
    return None, None, lambda: (None, "cpu_unavailable", False)


def _worker_npu_device_hooks() -> tuple[
    Callable[[], None] | None,
    Callable[[], None] | None,
    Callable[[bool], WorkerMemorySnapshot],
]:
    """Return NPU sync, peak-reset, and peak-memory reader inside the worker process."""

    worker_pid = os.getpid()
    npu = getattr(torch, "npu", None)
    is_npu_avail = getattr(npu, "is_available", None)
    if callable(is_npu_avail):
        try:
            if bool(is_npu_avail()):
                sync_fn = getattr(npu, "synchronize", None)
                reset_fn = getattr(npu, "reset_peak_memory_stats", None)
                active_sync = sync_fn if callable(sync_fn) else None
                active_reset = reset_fn if callable(reset_fn) else None

                def _read_worker_peak(reset_done: bool) -> WorkerMemorySnapshot:
                    try:
                        if active_sync is not None:
                            active_sync()
                        peak = int(npu.max_memory_allocated())
                    except Exception:
                        return WorkerMemorySnapshot(
                            peak_memory_bytes=None,
                            memory_source="worker_memory_read_failed",
                            device_verified=False,
                            memory_reset_before_run=reset_done,
                            worker_pid=worker_pid,
                        )
                    return WorkerMemorySnapshot(
                        peak_memory_bytes=peak,
                        memory_source="worker.torch.npu.max_memory_allocated",
                        device_verified=True,
                        memory_reset_before_run=reset_done,
                        worker_pid=worker_pid,
                    )

                return active_sync, active_reset, _read_worker_peak
        except Exception:
            pass
    return (
        None,
        None,
        lambda _reset_done: WorkerMemorySnapshot(
            peak_memory_bytes=None,
            memory_source="worker_npu_unavailable",
            device_verified=False,
            memory_reset_before_run=False,
            worker_pid=worker_pid,
        ),
    )


def validate_ascend_decode_plan_config(
    config: OrdinaryMoEDecodeConfig,
    plan: IntegrationPlan,
) -> None:
    """Fail closed on config/plan pairs rejected by PR #916 and Ascend LogP (#1375)."""

    ffn_r = plan.implementation_for("ffn", "rollout") is Implementation.RL_KERNEL
    attn_r = plan.implementation_for("attention", "rollout") is Implementation.RL_KERNEL
    logp_r = plan.implementation_for("logp", "rollout") is Implementation.RL_KERNEL
    if (ffn_r or attn_r) and config.graph_mode != "eager":
        raise ValueError(
            "deterministic Ascend MoE rollout requires graph_mode='eager' "
            f"(enforce_eager=True), got graph_mode={config.graph_mode!r}"
        )
    if logp_r and (config.top_p != 1.0 or config.top_k > 0):
        raise ValueError(
            "strict Ascend rollout LogP does not support top_p != 1.0 or top_k > 0 "
            f"(got top_p={config.top_p}, top_k={config.top_k}); "
            "disable sampling filters (top_p=1.0, top_k=-1) for full-vocabulary scoring"
        )


def _parse_installed_hook_entries(raw_hooks: str | None) -> tuple[str, ...]:
    """Split comma-joined hook readback while keeping ``*.q_norm,k_norm,rotary_emb`` intact."""

    if not raw_hooks:
        return ()
    tokens = [part.strip() for part in str(raw_hooks).split(",") if part.strip()]
    entries: list[str] = []
    seen: set[str] = set()
    idx = 0
    while idx < len(tokens):
        if (
            tokens[idx].endswith(".q_norm")
            and idx + 2 < len(tokens)
            and tokens[idx + 1] == "k_norm"
            and tokens[idx + 2] == "rotary_emb"
        ):
            entry = f"{tokens[idx]},k_norm,rotary_emb"
            idx += 3
        else:
            entry = tokens[idx]
            idx += 1
        if entry not in seen:
            seen.add(entry)
            entries.append(entry)
    return tuple(entries)


def _collect_instance_local_hook_counts(model: Any) -> dict[str, Any]:
    """Inspect PR #916 instance-local MoE attention/QK/block-norm binding markers."""

    visited: list[Any] = []
    seen: set[int] = set()
    if hasattr(model, "modules") and callable(model.modules):
        for sub in model.modules():
            if sub is not None and id(sub) not in seen:
                seen.add(id(sub))
                visited.append(sub)
    stack: list[Any] = [model]
    while stack:
        cur = stack.pop()
        if cur is None:
            continue
        if id(cur) not in seen:
            seen.add(id(cur))
            visited.append(cur)
        for attr in ("language_model", "model", "lm_head", "self_attn"):
            child = getattr(cur, attr, None)
            if child is not None and id(child) not in seen:
                stack.append(child)
        layers = getattr(cur, "layers", None)
        if isinstance(layers, (list, tuple)):
            for layer in layers:
                if layer is not None and id(layer) not in seen:
                    stack.append(layer)

    attn_bound = 0
    qk_bound = 0
    block_norm_bound = 0
    layer_binding: dict[str, list[int]] | None = None
    for sub in visited:
        if bool(getattr(sub, "_rl_kernel_ascend_attention_bound", False)):
            attn_bound += 1
        if bool(getattr(sub, "_rl_kernel_ascend_qk_bound", False)):
            qk_bound += 1
        if bool(getattr(sub, "_rl_kernel_ascend_block_norm_bound", False)):
            block_norm_bound += 1
        raw_binding = getattr(sub, "_rl_kernel_moe_layer_binding", None)
        if layer_binding is None and isinstance(raw_binding, Mapping):
            layer_binding = {
                str(k): [int(v) for v in vals]
                for k, vals in raw_binding.items()
                if isinstance(vals, Sequence)
            }
    summary: dict[str, Any] = {}
    if attn_bound:
        summary["bound_ascend_attention_layers"] = attn_bound
    if qk_bound:
        summary["bound_ascend_qk_layers"] = qk_bound
    if block_norm_bound:
        summary["bound_ascend_block_norm_models"] = block_norm_bound
    if layer_binding is not None:
        summary["moe_layer_binding"] = layer_binding
    return summary


def _verify_integration_and_projections(
    *,
    integration: VllmIntegration | None,
    model: Any | None,
    projection_counter: ProjectionExecutionCounter | None,
    allow_unbound_linear_attention: bool = False,
) -> tuple[dict[str, Any], dict[str, int], dict[str, dict[str, Any]]]:
    """Verify hooks and projection counts according to the active IntegrationPlan."""

    hook_summary: dict[str, Any] = {}
    operator_routing: dict[str, dict[str, Any]] = {}
    require_attn_proj = True
    require_lm_head = True

    if integration is not None:
        installed_allow = getattr(integration, "_allow_unbound_linear_attention", None)
        if installed_allow is not None and bool(installed_allow) != allow_unbound_linear_attention:
            raise RuntimeError(
                "active vLLM integration allow_unbound_linear_attention="
                f"{bool(installed_allow)} does not match requested "
                f"allow_unbound_linear_attention={allow_unbound_linear_attention}"
            )
        plan = integration.plan
        require_moe_ffn = plan.implementation_for("ffn", "rollout") is Implementation.RL_KERNEL
        require_attn_proj = (
            plan.implementation_for("attention", "rollout") is Implementation.RL_KERNEL
        )
        require_lm_head = plan.implementation_for("logp", "rollout") is Implementation.RL_KERNEL
        hook_summary = assert_qwen_moe_rollout_hooks_active(
            integration,
            model=model,
            require_moe_ffn=require_moe_ffn,
            require_attention_projections=require_attn_proj,
            require_lm_head=require_lm_head,
            allow_unbound_linear_attention=allow_unbound_linear_attention,
        )
        unbound_linear = hook_summary.get("unbound_linear_attention_layers")
        if unbound_linear and not allow_unbound_linear_attention:
            raise RuntimeError(
                f"hybrid model has {len(unbound_linear)} unbound linear-attention (GDN) "
                f"layers {tuple(unbound_linear)}; strict GDN guard is fail-closed across "
                "all Ascend rollout plans (pass allow_unbound_linear_attention=True only "
                "for selective full-attention/MoE diagnostics)"
            )
        hook_summary["allow_unbound_linear_attention"] = allow_unbound_linear_attention
        if model is not None:
            hook_summary.update(_collect_instance_local_hook_counts(model))

        readback = integration.readback()
        operators_rb = readback.get("operators", {})
        installed_hooks_rb = readback.get("installed_hooks", {})
        parsed_hooks_map: dict[str, list[str]] = {}
        for mod in ("ffn", "attention", "logp"):
            req_impl = plan.implementation_for(mod, "rollout").value
            mod_hooks = list(_parse_installed_hook_entries(installed_hooks_rb.get(mod)))
            if mod_hooks:
                parsed_hooks_map[mod] = mod_hooks
            entry = operators_rb.get(mod)
            if isinstance(entry, Mapping):
                prov = entry.get("provenance", {})
                exec_prov = prov.get("execution", {}) if isinstance(prov, Mapping) else {}
                fallback_flag = bool(
                    (isinstance(prov, Mapping) and prov.get("fallback", False))
                    or (isinstance(exec_prov, Mapping) and exec_prov.get("fallback", False))
                )
                row: dict[str, Any] = {
                    "requested": req_impl,
                    "actual": entry.get("backend_id"),
                    "call_count": int(entry.get("call_count", 0)),
                    "installed_hooks": mod_hooks,
                }
                if "execution_mode" in entry:
                    row["execution_mode"] = entry["execution_mode"]
                if isinstance(prov, Mapping) and (
                    "fallback" in prov
                    or (isinstance(exec_prov, Mapping) and "fallback" in exec_prov)
                ):
                    row["fallback"] = fallback_flag
                if req_impl == "rl_kernel" and fallback_flag:
                    raise RuntimeError(
                        f"RL-Kernel route for {mod} reported fallback=True: {row}"
                    )
                if mod == "ffn" and isinstance(exec_prov, Mapping):
                    for key in (
                        "router_backend",
                        "router_runtime_value_checks",
                        "router_cross_platform_exact_declared",
                        "combine_order",
                        "weight_layout",
                        "has_shared_expert",
                    ):
                        if key in exec_prov:
                            row[key] = exec_prov[key]
                if mod == "logp":
                    if isinstance(prov, Mapping) and "strict_entrypoint" in prov:
                        row["strict_entrypoint"] = prov["strict_entrypoint"]
                    if isinstance(exec_prov, Mapping) and "logprobs_mode" in exec_prov:
                        row["logprobs_mode"] = exec_prov["logprobs_mode"]
                operator_routing[mod] = row
            else:
                operator_routing[mod] = {
                    "requested": req_impl,
                    "actual": None,
                    "call_count": 0,
                    "installed_hooks": mod_hooks,
                }
        if parsed_hooks_map:
            hook_summary["installed_hooks"] = parsed_hooks_map

    projection_counts: dict[str, int] = {}
    if projection_counter is not None:
        projection_counts = projection_counter.assert_executed(
            require_qkv=require_attn_proj,
            require_o_proj=require_attn_proj,
            require_lm_head=require_lm_head,
        )
    return hook_summary, projection_counts, operator_routing


def run_ordinary_moe_decode_baseline(
    config: OrdinaryMoEDecodeConfig,
    prompt_token_ids: Sequence[Sequence[int]],
    step_fn: Callable[[str, int, Sequence[Sequence[int]]], DecodeStepOutput],
    *,
    integration: VllmIntegration | None = None,
    model: Any | None = None,
    projection_counter: ProjectionExecutionCounter | None = None,
    memory_probe: Callable[[], tuple[int | None, str, bool]] | None = None,
    sync_device: Callable[[], None] | None = None,
    reset_peak_memory: Callable[[], None] | None = None,
    timer: Callable[[], float] = time.perf_counter,
) -> OrdinaryMoEDecodeBaselineReport:
    """Execute 1 prefill + (max_new_tokens - 1) ordinary decode steps with validation.

    ``step_fn(phase, step_index, step_input_ids)`` executes one engine step and
    returns ``DecodeStepOutput(token_ids, target_logprobs, kv_state)``.
    """

    if not prompt_token_ids:
        raise ValueError("prompt_token_ids must contain at least one request")
    if integration is not None:
        validate_ascend_decode_plan_config(config, integration.plan)
    batch_size = len(prompt_token_ids)
    prompts = tuple(tuple(int(tok) for tok in seq) for seq in prompt_token_ids)
    for req_idx, seq in enumerate(prompts):
        if not seq:
            raise ValueError(f"prompt_token_ids[{req_idx}] must be non-empty")

    default_sync, default_reset, default_probe = _default_device_hooks(model=model)
    active_sync = sync_device if sync_device is not None else default_sync
    active_reset = reset_peak_memory if reset_peak_memory is not None else default_reset
    active_probe = memory_probe if memory_probe is not None else default_probe

    memory_reset_done = False
    if active_reset is not None:
        active_reset()
        memory_reset_done = True

    prompt_lengths = tuple(len(seq) for seq in prompts)
    prev_seq_lens = [0] * batch_size
    generated_per_req: list[list[int]] = [[] for _ in range(batch_size)]
    logprobs_per_req: list[list[float]] = [[] for _ in range(batch_size)]
    records: list[DecodeStepRecord] = []
    tracked_request_ids: tuple[str, ...] = ()

    prefill_time_ms = 0.0
    decode_time_ms = 0.0
    current_inputs: tuple[tuple[int, ...], ...] = prompts

    for step_idx in range(config.max_new_tokens):
        phase = "prefill" if step_idx == 0 else "decode"
        if active_sync is not None:
            active_sync()
        t0 = timer()
        step_out = step_fn(phase, step_idx, current_inputs)
        if active_sync is not None:
            active_sync()
        elapsed_ms = max(0.0, (timer() - t0) * 1000.0)

        if step_out.kv_state.phase != phase:
            raise ValueError(
                f"step {step_idx} expected kv_state.phase={phase!r}, "
                f"got {step_out.kv_state.phase!r}"
            )
        if step_out.kv_state.block_size != config.block_size:
            raise ValueError(
                f"step {step_idx} kv_state.block_size={step_out.kv_state.block_size} != "
                f"config.block_size={config.block_size}"
            )
        if step_idx == 0 and step_out.kv_state.request_ids:
            tracked_request_ids = tuple(str(r) for r in step_out.kv_state.request_ids)
        validate_paged_kv_step(
            step_out.kv_state,
            expected_prev_seq_lens=prev_seq_lens,
            expected_query_lens=[len(seq) for seq in current_inputs],
            expected_request_ids=tracked_request_ids if tracked_request_ids else None,
            graph_mode=config.graph_mode,
        )
        if len(step_out.token_ids) != batch_size or len(step_out.target_logprobs) != batch_size:
            raise ValueError(
                f"step {step_idx} token/logprob counts must match batch_size={batch_size}"
            )

        next_inputs: list[tuple[int, ...]] = []
        clean_tokens: list[int] = []
        clean_logprobs: list[float] = []
        for req_idx in range(batch_size):
            tok = int(step_out.token_ids[req_idx])
            lp = float(step_out.target_logprobs[req_idx])
            if not math.isfinite(lp):
                raise RuntimeError(
                    f"non-finite target logprob at step={step_idx} request={req_idx}: {lp}"
                )
            clean_tokens.append(tok)
            clean_logprobs.append(lp)
            generated_per_req[req_idx].append(tok)
            logprobs_per_req[req_idx].append(lp)
            next_inputs.append((tok,))
            prev_seq_lens[req_idx] = int(step_out.kv_state.actual_seq_lens[req_idx])

        if phase == "prefill":
            prefill_time_ms += elapsed_ms
        else:
            decode_time_ms += elapsed_ms

        records.append(
            DecodeStepRecord(
                step_index=step_idx,
                phase=phase,
                token_ids=tuple(clean_tokens),
                target_logprobs=tuple(clean_logprobs),
                cache_positions=step_out.kv_state.cache_positions,
                actual_seq_lens=step_out.kv_state.actual_seq_lens,
                step_time_ms=elapsed_ms,
                request_ids=step_out.kv_state.request_ids,
                worker_request_ids=step_out.kv_state.request_ids,
                query_lens=step_out.kv_state.query_lens,
                kv_cache_group_id=step_out.kv_state.kv_cache_group_id,
            )
        )
        current_inputs = tuple(next_inputs)

    hook_summary, projection_counts, operator_routing = _verify_integration_and_projections(
        integration=integration,
        model=model,
        projection_counter=projection_counter,
        allow_unbound_linear_attention=config.allow_unbound_linear_attention,
    )

    peak_mem, mem_source, device_verified = active_probe()

    total_time_ms = prefill_time_ms + decode_time_ms
    prefill_tokens = sum(prompt_lengths)
    decode_tokens = batch_size * max(0, config.max_new_tokens - 1)
    prefill_tps = (
        (prefill_tokens / (prefill_time_ms / 1000.0)) if prefill_time_ms > 0.0 else 0.0
    )
    decode_tps = (
        (decode_tokens / (decode_time_ms / 1000.0)) if decode_time_ms > 0.0 else 0.0
    )

    perf = BaselinePerformanceRecord(
        prefill_time_ms=prefill_time_ms,
        decode_time_ms=decode_time_ms,
        total_time_ms=total_time_ms,
        prefill_tokens=prefill_tokens,
        decode_tokens=decode_tokens,
        prefill_tokens_per_s=prefill_tps,
        decode_tokens_per_s=decode_tps,
        peak_memory_bytes=peak_mem,
        memory_source=mem_source,
        device_verified=device_verified,
        timing_synchronized=active_sync is not None,
        memory_reset_before_run=memory_reset_done,
        worker_pid=os.getpid() if device_verified and memory_probe is None else None,
    )

    return OrdinaryMoEDecodeBaselineReport(
        schema_version=BASELINE_SCHEMA_VERSION,
        config=config,
        prompt_lengths=prompt_lengths,
        generated_token_ids=tuple(tuple(seq) for seq in generated_per_req),
        target_logprobs=tuple(tuple(seq) for seq in logprobs_per_req),
        steps=tuple(records),
        performance=perf,
        projection_counts=projection_counts,
        hook_summary=hook_summary,
        operator_routing=operator_routing,
        request_ids=tracked_request_ids,
        worker_request_ids=tracked_request_ids,
        kv_cache_group_id=records[0].kv_cache_group_id if records else None,
    )


_WORKER_TRACE_SESSION_ATTR = "_rlk_decode_baseline_trace_session"


def _unwrap_cpu_buffer(obj: Any) -> Any:
    if obj is None or isinstance(obj, torch.Tensor):
        return obj
    cpu_attr = getattr(obj, "cpu", None)
    if isinstance(cpu_attr, torch.Tensor):
        return cpu_attr
    np_attr = getattr(obj, "np", None)
    if np_attr is not None and not callable(np_attr):
        return np_attr
    return obj


def _as_int_list(obj: Any) -> list[int] | None:
    raw = _unwrap_cpu_buffer(obj)
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        flat = raw.detach().to(device="cpu").reshape(-1)
        return [int(v) for v in flat.tolist()]
    if hasattr(raw, "tolist") and not isinstance(raw, (list, tuple)):
        data = raw.tolist()
        if isinstance(data, list):
            if data and isinstance(data[0], list):
                flat_list: list[int] = []
                for row in data:
                    flat_list.extend(int(v) for v in row)
                return flat_list
            return [int(v) for v in data]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [int(v) for v in raw]
    return None


def _extract_attr_int_list(owner: Any, *attr_names: str) -> list[int] | None:
    if owner is None:
        return None
    for name in attr_names:
        val = getattr(owner, name, None)
        if val is not None:
            parsed = _as_int_list(val)
            if parsed is not None:
                return parsed
    return None


def _extract_block_table_2d(source: Any, *, group_id: int = 0) -> torch.Tensor | None:
    if source is None:
        return None
    if isinstance(source, torch.Tensor):
        if source.ndim == 2:
            return source.detach().to(device="cpu", dtype=torch.int32)
        return None
    # vLLM V1 MultiGroupBlockTable -> target KV cache group BlockTable
    nested_tables = getattr(source, "block_tables", None)
    if isinstance(nested_tables, Sequence) and nested_tables:
        if 0 <= group_id < len(nested_tables):
            return _extract_block_table_2d(nested_tables[group_id], group_id=0)
        return None
    # vLLM V1 BlockTable exposes CPU/device tensors or numpy arrays
    get_cpu = getattr(source, "get_cpu_tensor", None)
    if callable(get_cpu):
        tensor = get_cpu()
        if isinstance(tensor, torch.Tensor) and tensor.ndim == 2:
            return tensor.detach().to(device="cpu", dtype=torch.int32)
    for attr_name in ("block_table_cpu", "block_table_np", "block_table"):
        candidate = getattr(source, attr_name, None)
        if candidate is not None and candidate is not source:
            parsed = _extract_block_table_2d(candidate, group_id=group_id)
            if parsed is not None:
                return parsed
    get_dev = getattr(source, "get_device_tensor", None)
    if callable(get_dev):
        tensor = get_dev()
        if isinstance(tensor, torch.Tensor) and tensor.ndim == 2:
            return tensor.detach().to(device="cpu", dtype=torch.int32)
    if hasattr(source, "tolist") and not isinstance(source, (list, tuple)):
        data = source.tolist()
        if isinstance(data, list) and data and isinstance(data[0], list):
            return torch.tensor(data, dtype=torch.int32)
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)) and source:
        first = source[0]
        if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
            return torch.tensor([[int(v) for v in row] for row in source], dtype=torch.int32)
        # Indexed MultiGroupBlockTable (supports __getitem__(group_id) returning BlockTable)
        if not isinstance(first, (int, float)):
            if 0 <= group_id < len(source):
                return _extract_block_table_2d(source[group_id], group_id=0)
            return None
    return None


def _extract_num_scheduled_tokens(scheduler_output: Any) -> dict[str, int] | None:
    if scheduler_output is None:
        return None
    mapping = getattr(scheduler_output, "num_scheduled_tokens", None)
    if isinstance(mapping, Mapping):
        return {str(k): int(v) for k, v in mapping.items()}
    return None


def _extract_prev_computed_tokens(scheduler_output: Any) -> dict[str, int]:
    prev: dict[str, int] = {}
    if scheduler_output is None:
        return prev
    new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
    if isinstance(new_reqs, Sequence):
        for req in new_reqs:
            rid = getattr(req, "req_id", None)
            if rid is not None:
                prev[str(rid)] = int(getattr(req, "num_computed_tokens", 0))
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    if cached is not None:
        if isinstance(cached, Sequence):
            for req in cached:
                rid = getattr(req, "req_id", None)
                if rid is not None:
                    prev[str(rid)] = int(getattr(req, "num_computed_tokens", 0))
        else:
            req_ids = getattr(cached, "req_ids", None)
            computed = getattr(cached, "num_computed_tokens", None)
            if isinstance(req_ids, Sequence) and isinstance(computed, Sequence):
                for rid, count in zip(req_ids, computed, strict=True):
                    prev[str(rid)] = int(count)
    return prev


_LINEAR_OR_STATE_GROUP_MARKERS = (
    "mamba",
    "gdn",
    "deltanet",
    "linear_attention",
    "linearattention",
    "gla",
    "ssm",
)
_NON_FULL_ATTN_WINDOW_MARKERS = ("sliding", "chunked_local", "local_attention")


@dataclass(frozen=True)
class _KVGroupDescriptor:
    """Resolved metadata for one vLLM KV cache / attention group."""

    group_id: int
    spec_type: str
    builders: tuple[Any, ...]
    builder_names: tuple[str, ...]
    layer_names: tuple[str, ...]
    block_size: int | None
    is_linear_or_state: bool
    is_full_attention: bool

    def to_summary(self, *, total_groups: int) -> dict[str, Any]:
        return {
            "kv_cache_group_id": self.group_id,
            "spec_type": self.spec_type,
            "builders": list(self.builder_names),
            "layer_count": len(self.layer_names),
            "sample_layers": list(self.layer_names[:4]),
            "block_size": self.block_size,
            "is_full_attention": self.is_full_attention,
            "total_kv_cache_groups": total_groups,
        }


def _first_kv_cache_tensor(
    kv_caches: Any, *, preferred_layer_names: Sequence[str] = ()
) -> torch.Tensor | None:
    if isinstance(kv_caches, torch.Tensor):
        return kv_caches
    if isinstance(kv_caches, Mapping):
        for layer_name in preferred_layer_names:
            if layer_name in kv_caches:
                found = _first_kv_cache_tensor(kv_caches[layer_name])
                if found is not None:
                    return found
        for value in kv_caches.values():
            found = _first_kv_cache_tensor(value)
            if found is not None:
                return found
    elif isinstance(kv_caches, Sequence) and not isinstance(kv_caches, (str, bytes)):
        for item in kv_caches:
            found = _first_kv_cache_tensor(item)
            if found is not None:
                return found
    return None


def _resolve_worker_kv_geometry(
    worker: Any,
    model_runner: Any,
    *,
    kv_cache_group_id: int = 0,
    layer_names: Sequence[str] = (),
) -> tuple[int, int]:
    """Read ``(block_size, num_blocks)`` for the target KV cache group from the live worker."""

    block_size: int | None = None
    num_blocks: int | None = None

    kv_cache_cfg = getattr(model_runner, "kv_cache_config", None)
    if kv_cache_cfg is not None:
        raw_nb = getattr(kv_cache_cfg, "num_blocks", None)
        if raw_nb is not None:
            num_blocks = int(raw_nb)
        groups = getattr(kv_cache_cfg, "kv_cache_groups", None)
        if isinstance(groups, Sequence) and 0 <= kv_cache_group_id < len(groups):
            spec = getattr(groups[kv_cache_group_id], "kv_cache_spec", None)
            raw_bs = getattr(spec, "block_size", None)
            if raw_bs is not None:
                block_size = int(raw_bs)

    for owner in (worker, model_runner):
        vllm_cfg = getattr(owner, "vllm_config", None)
        cache_cfg = getattr(vllm_cfg, "cache_config", None) or getattr(owner, "cache_config", None)
        if cache_cfg is not None:
            if block_size is None:
                raw_bs = getattr(cache_cfg, "block_size", None)
                if raw_bs is not None:
                    block_size = int(raw_bs)
            if num_blocks is None:
                for attr in ("num_gpu_blocks", "num_blocks"):
                    raw_nb = getattr(cache_cfg, attr, None)
                    if raw_nb is not None:
                        num_blocks = int(raw_nb)
                        break

    kv_caches = getattr(model_runner, "kv_caches", None)
    if kv_caches is None:
        kv_caches = getattr(worker, "kv_caches", None)
    kv_tensor = _first_kv_cache_tensor(kv_caches, preferred_layer_names=layer_names)
    if kv_tensor is not None:
        if kv_tensor.ndim == 5:
            # [2, num_blocks, block_size, Hkv, D]
            if num_blocks is None:
                num_blocks = int(kv_tensor.size(1))
            if block_size is None:
                block_size = int(kv_tensor.size(2))
        elif kv_tensor.ndim == 4:
            # [num_blocks, block_size, Hkv, D]
            if num_blocks is None:
                num_blocks = int(kv_tensor.size(0))
            if block_size is None:
                block_size = int(kv_tensor.size(1))

    if block_size is None or num_blocks is None:
        raise RuntimeError(
            "worker KV trace could not resolve KV cache geometry from worker "
            f"(kv_cache_group_id={kv_cache_group_id}, "
            f"block_size={block_size}, num_blocks={num_blocks})"
        )
    return block_size, num_blocks


def _unwrap_attn_metadata(metadata: Any, *, preferred_layer_names: Sequence[str] = ()) -> Any:
    if isinstance(metadata, Mapping):
        for layer_name in preferred_layer_names:
            val = metadata.get(layer_name)
            if val is not None:
                return val
        for value in metadata.values():
            if value is not None:
                return value
        return None
    return metadata


def _classify_kv_group(
    group_id: int,
    *,
    spec: Any,
    builders: Sequence[Any],
    layer_names: Sequence[str],
    backend_names: Sequence[str] = (),
) -> _KVGroupDescriptor:
    spec_type = type(spec).__name__ if spec is not None else "unknown"
    builder_names = tuple(type(b).__name__ for b in builders)
    tokens = " ".join(
        [
            spec_type,
            str(getattr(spec, "type_id", "")),
            *builder_names,
            *backend_names,
        ]
    ).lower()
    is_linear_or_state = any(marker in tokens for marker in _LINEAR_OR_STATE_GROUP_MARKERS)
    is_non_full_window = any(marker in tokens for marker in _NON_FULL_ATTN_WINDOW_MARKERS)
    is_full_attention = (
        ("fullattention" in tokens) or (not is_linear_or_state and not is_non_full_window)
    )
    raw_bs = getattr(spec, "block_size", None) if spec is not None else None
    return _KVGroupDescriptor(
        group_id=group_id,
        spec_type=spec_type,
        builders=tuple(builders),
        builder_names=builder_names,
        layer_names=tuple(str(name) for name in layer_names),
        block_size=int(raw_bs) if raw_bs is not None else None,
        is_linear_or_state=is_linear_or_state,
        is_full_attention=is_full_attention,
    )


def _discover_worker_kv_groups(model_runner: Any) -> list[_KVGroupDescriptor]:
    """Discover per-KV-cache-group attention metadata builders on a vLLM V1 worker."""

    kv_cache_cfg = getattr(model_runner, "kv_cache_config", None)
    kv_groups_cfg = getattr(kv_cache_cfg, "kv_cache_groups", None)
    kv_groups_list = list(kv_groups_cfg) if isinstance(kv_groups_cfg, Sequence) else []

    attn_groups_raw = getattr(model_runner, "attn_groups", None)
    attn_groups_list = list(attn_groups_raw) if isinstance(attn_groups_raw, Sequence) else []

    flat_builders_raw = getattr(model_runner, "attn_metadata_builders", None)
    flat_builders = list(flat_builders_raw) if isinstance(flat_builders_raw, Sequence) else []

    single_builder = getattr(model_runner, "attn_metadata_builder", None)

    num_groups = max(len(kv_groups_list), len(attn_groups_list), len(flat_builders))
    if num_groups == 0 and single_builder is not None:
        num_groups = 1

    def _append_builder(
        candidate: Any, target: list[Any], seen_ids: set[int]
    ) -> None:
        if candidate is not None and callable(getattr(candidate, "build", None)):
            if id(candidate) not in seen_ids:
                seen_ids.add(id(candidate))
                target.append(candidate)

    descriptors: list[_KVGroupDescriptor] = []
    for g_idx in range(num_groups):
        spec = None
        layer_names: list[str] = []
        builders: list[Any] = []
        backend_names: list[str] = []
        seen_builder_ids: set[int] = set()

        if g_idx < len(kv_groups_list):
            g_cfg = kv_groups_list[g_idx]
            spec = getattr(g_cfg, "kv_cache_spec", None)
            raw_layers = getattr(g_cfg, "layer_names", None)
            if isinstance(raw_layers, Sequence) and not isinstance(raw_layers, (str, bytes)):
                layer_names.extend(str(name) for name in raw_layers)

        if g_idx < len(attn_groups_list):
            entry = attn_groups_list[g_idx]
            items = entry if isinstance(entry, Sequence) else (entry,)
            for ag in items:
                if spec is None:
                    spec = getattr(ag, "kv_cache_spec", None)
                backend = getattr(ag, "backend", None)
                if backend is not None:
                    backend_names.append(
                        backend.__name__ if isinstance(backend, type) else type(backend).__name__
                    )
                ag_layers = getattr(ag, "layer_names", None)
                if isinstance(ag_layers, Sequence) and not isinstance(ag_layers, (str, bytes)):
                    for ln in ag_layers:
                        if str(ln) not in layer_names:
                            layer_names.append(str(ln))
                _append_builder(
                    getattr(ag, "metadata_builder", None), builders, seen_builder_ids
                )
                ag_builders = getattr(ag, "metadata_builders", None)
                if isinstance(ag_builders, Sequence):
                    for b in ag_builders:
                        _append_builder(b, builders, seen_builder_ids)

        if g_idx < len(flat_builders):
            _append_builder(flat_builders[g_idx], builders, seen_builder_ids)
        if g_idx == 0 and single_builder is not None:
            _append_builder(single_builder, builders, seen_builder_ids)

        descriptors.append(
            _classify_kv_group(
                g_idx,
                spec=spec,
                builders=builders,
                layer_names=layer_names,
                backend_names=backend_names,
            )
        )
    return descriptors


def _select_worker_kv_group(
    model_runner: Any,
    *,
    target_kv_cache_group_id: int | None = None,
) -> tuple[_KVGroupDescriptor, int]:
    """Select the target full-attention paged KV cache group on a vLLM worker."""

    groups = _discover_worker_kv_groups(model_runner)
    total_groups = len(groups)
    if target_kv_cache_group_id is not None:
        if target_kv_cache_group_id < 0:
            raise ValueError(
                f"kv_cache_group_id must be >= 0, got {target_kv_cache_group_id}"
            )
        if groups:
            if target_kv_cache_group_id >= len(groups):
                raise ValueError(
                    f"kv_cache_group_id={target_kv_cache_group_id} out of range "
                    f"[0, {len(groups)})"
                )
            return groups[target_kv_cache_group_id], total_groups
        return (
            _KVGroupDescriptor(
                group_id=target_kv_cache_group_id,
                spec_type="explicit",
                builders=(),
                builder_names=(),
                layer_names=(),
                block_size=None,
                is_linear_or_state=False,
                is_full_attention=True,
            ),
            1,
        )

    if not groups:
        return (
            _KVGroupDescriptor(
                group_id=0,
                spec_type="default",
                builders=(),
                builder_names=(),
                layer_names=(),
                block_size=None,
                is_linear_or_state=False,
                is_full_attention=True,
            ),
            1,
        )

    full_attn = [g for g in groups if g.is_full_attention and not g.is_linear_or_state]
    if not full_attn:
        summary = [
            f"group[{g.group_id}](spec={g.spec_type}, builders={list(g.builder_names)})"
            for g in groups
        ]
        raise RuntimeError(
            "no full-attention paged KV cache group found among worker attention groups: "
            + ", ".join(summary)
        )

    # Prefer explicit FullAttentionSpec / Ascend / RL-Kernel attention group when multiple exist.
    for candidate in full_attn:
        if "fullattention" in candidate.spec_type.lower() or any(
            kw in name.lower()
            for name in candidate.builder_names
            for kw in ("rlkernel", "ascend", "flash")
        ):
            return candidate, total_groups
    return full_attn[0], total_groups


def _capture_worker_kv_step(
    worker: Any,
    scheduler_output: Any,
    *,
    pre_scheduled_tokens: dict[str, int] | None,
    pre_prev_computed: dict[str, int],
    captured_attn_metadata: Any,
    captured_common_attn_metadata: Any,
    selected_group: _KVGroupDescriptor,
    step_time_ms: float,
    timing_synchronized: bool,
) -> dict[str, Any] | None:
    """Extract live per-request KV schedule metadata inside the executing worker."""

    model_runner = getattr(worker, "model_runner", worker)
    input_batch = getattr(model_runner, "input_batch", None)
    attn_metadata = _unwrap_attn_metadata(
        captured_attn_metadata,
        preferred_layer_names=selected_group.layer_names,
    )
    if attn_metadata is None:
        attn_metadata = _unwrap_attn_metadata(
            getattr(model_runner, "last_attn_metadata", None)
            or getattr(model_runner, "attn_metadata", None),
            preferred_layer_names=selected_group.layer_names,
        )
    common_meta = captured_common_attn_metadata

    request_ids: list[str] = []
    if input_batch is not None and getattr(input_batch, "req_ids", None) is not None:
        batch_req_ids = [str(rid) for rid in input_batch.req_ids]
        if pre_scheduled_tokens is not None:
            request_ids = [rid for rid in batch_req_ids if pre_scheduled_tokens.get(rid, 0) > 0]
            missing = [
                rid
                for rid, cnt in pre_scheduled_tokens.items()
                if cnt > 0 and rid not in request_ids
            ]
            if missing:
                raise RuntimeError(
                    "scheduled requests missing from worker input_batch.req_ids: "
                    f"{missing!r}"
                )
        else:
            request_ids = batch_req_ids
    elif pre_scheduled_tokens is not None:
        request_ids = [rid for rid, cnt in pre_scheduled_tokens.items() if cnt > 0]
    else:
        raise RuntimeError(
            "worker step trace could not determine scheduled request_ids "
            "from input_batch or scheduler_output"
        )

    if not request_ids:
        return None
    batch_size = len(request_ids)

    # 1. Query lengths from attention metadata / model_runner and scheduler_output.
    starts = (
        _extract_attr_int_list(
            common_meta, "query_start_loc_cpu", "query_start_loc"
        )
        or _extract_attr_int_list(
            attn_metadata,
            "_rlk_query_start_loc_cpu",
            "query_start_loc_cpu",
            "query_start_loc",
        )
        or _extract_attr_int_list(model_runner, "query_start_loc_cpu", "query_start_loc")
    )
    attn_query_lens: list[int] | None = None
    if starts is not None and len(starts) >= batch_size + 1:
        attn_query_lens = [int(starts[i + 1]) - int(starts[i]) for i in range(batch_size)]

    sched_query_lens: list[int] | None = None
    if pre_scheduled_tokens is not None and all(rid in pre_scheduled_tokens for rid in request_ids):
        sched_query_lens = [int(pre_scheduled_tokens[rid]) for rid in request_ids]

    if attn_query_lens is not None and sched_query_lens is not None:
        if attn_query_lens != sched_query_lens:
            raise RuntimeError(
                f"worker query_lens mismatch: attn_metadata={attn_query_lens} "
                f"!= scheduler_output={sched_query_lens}"
            )
        query_lens = attn_query_lens
    elif attn_query_lens is not None:
        query_lens = attn_query_lens
    elif sched_query_lens is not None:
        query_lens = sched_query_lens
    else:
        raise RuntimeError("worker step trace could not determine query_lens")

    # 2. Padded upper bound (if any) and exact actual_seq_lens.
    padded_upper_raw = _extract_attr_int_list(
        common_meta, "seq_lens_cpu_upper_bound"
    ) or _extract_attr_int_list(attn_metadata, "seq_lens_cpu_upper_bound")
    padded_upper = (
        padded_upper_raw[:batch_size]
        if padded_upper_raw is not None and len(padded_upper_raw) >= batch_size
        else None
    )

    actual_seq_lens_raw = (
        _extract_attr_int_list(common_meta, "seq_lens_cpu", "seq_lens")
        or _extract_attr_int_list(attn_metadata, "seq_lens_cpu", "seq_lens", "seq_lens_list")
        or _extract_attr_int_list(model_runner, "seq_lens_cpu", "seq_lens")
    )
    if actual_seq_lens_raw is None and padded_upper is None:
        # Only fall back to _rlk_seq_lens_cpu when no static-pad upper bound exists.
        actual_seq_lens_raw = _extract_attr_int_list(attn_metadata, "_rlk_seq_lens_cpu")
    if actual_seq_lens_raw is not None and len(actual_seq_lens_raw) >= batch_size:
        actual_seq_lens = actual_seq_lens_raw[:batch_size]
    elif all(rid in pre_prev_computed for rid in request_ids):
        actual_seq_lens = [
            int(pre_prev_computed[rid]) + int(query_lens[i])
            for i, rid in enumerate(request_ids)
        ]
    else:
        raise RuntimeError("worker step trace could not determine actual_seq_lens")

    # 3. Actual worker phase derived from worker's pre-step computed counts.
    prev_lens: list[int] = []
    for i, rid in enumerate(request_ids):
        if rid in pre_prev_computed:
            prev_lens.append(int(pre_prev_computed[rid]))
        else:
            prev_lens.append(int(actual_seq_lens[i]) - int(query_lens[i]))
    if all(p == 0 for p in prev_lens):
        phase = "prefill"
    elif all(p > 0 for p in prev_lens):
        phase = "decode"
    else:
        phase = "mixed"

    # 4. Ascend builds the physical slot mapping from runner.positions.np.
    # With M-RoPE the ordinary device positions buffer can still contain zeros;
    # if a 2-D [3, T] MRoPE host buffer is supplied, all 3 text axes must agree.
    total_tokens = sum(query_lens)
    host_positions = getattr(getattr(model_runner, "positions", None), "np", None)
    if host_positions is not None:
        if host_positions.ndim == 1 and len(host_positions) >= total_tokens:
            positions_raw = _as_int_list(host_positions[:total_tokens])
        elif (
            host_positions.ndim == 2
            and host_positions.shape[0] == 3
            and host_positions.shape[1] >= total_tokens
        ):
            axis0 = _as_int_list(host_positions[0, :total_tokens])
            axis1 = _as_int_list(host_positions[1, :total_tokens])
            axis2 = _as_int_list(host_positions[2, :total_tokens])
            if axis0 != axis1 or axis0 != axis2:
                raise RuntimeError(
                    "ordinary text-only decode baseline requires identical MRoPE "
                    "position axes across [3, T]"
                )
            positions_raw = axis0
        else:
            raise RuntimeError(f"invalid KV positions buffer shape: {host_positions.shape}")
    else:
        positions_raw = (
            _extract_attr_int_list(attn_metadata, "positions_cpu", "positions")
            or _extract_attr_int_list(common_meta, "positions_cpu", "positions")
            or _extract_attr_int_list(model_runner, "positions_cpu", "positions")
        )
    if positions_raw is not None and len(positions_raw) >= total_tokens and total_tokens > 0:
        cache_positions: list[int] = []
        cursor = 0
        for q_len in query_lens:
            if q_len < 1:
                raise RuntimeError(f"worker step trace saw non-positive query_len={q_len}")
            cache_positions.append(int(positions_raw[cursor + q_len - 1]))
            cursor += q_len
    else:
        cache_positions = [int(seq_len) - 1 for seq_len in actual_seq_lens]

    # 5. KV geometry and physical block tables for the selected attention KV cache group.
    block_size, num_blocks = _resolve_worker_kv_geometry(
        worker,
        model_runner,
        kv_cache_group_id=selected_group.group_id,
        layer_names=selected_group.layer_names,
    )
    max_needed_pages = max(
        1, max((seq_len + block_size - 1) // block_size for seq_len in actual_seq_lens)
    )

    bt_tensor: torch.Tensor | None = None
    for owner in (attn_metadata, common_meta):
        if owner is None:
            continue
        for attr_name in ("block_tables", "block_table", "block_table_tensor"):
            candidate = getattr(owner, attr_name, None)
            if candidate is not None:
                parsed = _extract_block_table_2d(candidate, group_id=selected_group.group_id)
                if parsed is not None:
                    bt_tensor = parsed[:batch_size]
                    break
        if bt_tensor is not None:
            break

    if bt_tensor is None and input_batch is not None:
        raw_bt = getattr(input_batch, "block_table", None)
        parsed = _extract_block_table_2d(raw_bt, group_id=selected_group.group_id)
        if parsed is not None:
            req_id_to_index = getattr(input_batch, "req_id_to_index", None)
            if isinstance(req_id_to_index, Mapping):
                row_indices = [int(req_id_to_index[rid]) for rid in request_ids]
                bt_tensor = parsed.index_select(0, torch.tensor(row_indices, dtype=torch.long))
            else:
                bt_tensor = parsed[:batch_size]

    if bt_tensor is None:
        raise RuntimeError(
            "worker step trace could not extract live block_tables from "
            "attn_metadata or input_batch"
        )
    if int(bt_tensor.size(0)) < batch_size:
        raise RuntimeError(
            f"worker block_tables has {int(bt_tensor.size(0))} rows for {batch_size} requests"
        )
    # A hybrid allocator page may be represented by consecutive kernel block IDs.
    # Use the selected worker table's declared split, independently of observed slots.
    tables = getattr(getattr(input_batch, "block_table", None), "block_tables", ())
    if selected_group.group_id < len(tables):
        table = tables[selected_group.group_id]
        split = int(
            getattr(table, "blocks_per_phys_block", getattr(table, "blocks_per_kv_block", 1))
        )
        if split > 1:
            if block_size % split or bt_tensor.size(1) < max_needed_pages * split:
                raise RuntimeError(f"incompatible split KV table: {block_size=}, {split=}, "
                                   f"shape={tuple(bt_tensor.shape)}")
            groups = bt_tensor[:, :max_needed_pages * split].reshape(batch_size, -1, split)
            first = groups[:, :, 0]
            offsets = torch.arange(split, device=groups.device)
            for row, length in enumerate(actual_seq_lens):
                pages = (length + block_size - 1) // block_size
                starts = first[row, :pages]
                if (starts % split).any() or not torch.equal(
                    groups[row, :pages], starts[:, None] + offsets
                ):
                    raise RuntimeError(f"invalid expanded KV block IDs for request {row}")
            bt_tensor = first // split
    slice_cols = min(int(bt_tensor.size(1)), max_needed_pages)
    block_tables_rows = [
        [int(v) for v in bt_tensor[i, :slice_cols].tolist()] for i in range(batch_size)
    ]

    # 6. Physical slot_mapping (optional, validated against block_tables on driver).
    slot_mapping_raw = (
        _extract_attr_int_list(attn_metadata, "slot_mapping_cpu", "slot_mapping")
        or _extract_attr_int_list(common_meta, "slot_mapping_cpu", "slot_mapping")
        or _extract_attr_int_list(model_runner, "slot_mapping_cpu", "slot_mapping")
    )
    slot_mapping = (
        slot_mapping_raw[:total_tokens]
        if slot_mapping_raw is not None and len(slot_mapping_raw) >= total_tokens
        else None
    )

    group_name = (
        f"{selected_group.spec_type}:"
        + (",".join(selected_group.builder_names) if selected_group.builder_names else "default")
    )
    return {
        "phase": phase,
        "request_ids": list(request_ids),
        "block_tables": block_tables_rows,
        "actual_seq_lens": [int(v) for v in actual_seq_lens],
        "query_lens": [int(v) for v in query_lens],
        "cache_positions": [int(v) for v in cache_positions],
        "block_size": int(block_size),
        "num_blocks": int(num_blocks),
        "padded_seq_len_upper_bound": (
            [int(v) for v in padded_upper] if padded_upper is not None else None
        ),
        "slot_mapping": [int(v) for v in slot_mapping] if slot_mapping is not None else None,
        "kv_cache_group_id": int(selected_group.group_id),
        "attention_group_name": group_name,
        "step_time_ms": float(step_time_ms),
        "timing_synchronized": bool(timing_synchronized),
    }


class _WorkerDecodeTraceSession:
    """In-worker state capturing per-step KV metadata, timing, and peak memory."""

    def __init__(self, worker: Any, *, kv_cache_group_id: int | None = None) -> None:
        self.worker = worker
        self.target_kv_cache_group_id = kv_cache_group_id
        self.selected_group: _KVGroupDescriptor | None = None
        self.total_kv_cache_groups: int = 1
        self.steps: list[dict[str, Any]] = []
        self._pop_cursor: int = 0
        self._orig_execute_model: Any = None
        self._patched_builders: list[tuple[Any, Any]] = []
        self._in_step: bool = False
        self._current_attn_metadata: Any = None
        self._current_common_attn_metadata: Any = None
        self._sync_fn, self._reset_fn, self._read_peak_fn = _worker_npu_device_hooks()
        self.memory_reset_before_run: bool = False

    def install(self) -> None:
        execute_model = getattr(self.worker, "execute_model", None)
        if not callable(execute_model):
            raise RuntimeError(
                "worker does not expose callable execute_model(...) for decode baseline capture"
            )
        model_runner = getattr(self.worker, "model_runner", self.worker)
        selected_group, total_groups = _select_worker_kv_group(
            model_runner,
            target_kv_cache_group_id=self.target_kv_cache_group_id,
        )
        self.selected_group = selected_group
        self.total_kv_cache_groups = total_groups

        if self._reset_fn is not None:
            self._reset_fn()
            self.memory_reset_before_run = True

        # Only hook metadata builders belonging to the selected full-attention KV cache group
        # so hybrid GDN/Mamba builders running earlier in the same step cannot shadow it.
        try:
            for builder in selected_group.builders:
                orig_build = builder.build
                session = self

                @wraps(orig_build)
                def _wrapped_build(
                    *b_args: Any,
                    _orig: Any = orig_build,
                    _session: _WorkerDecodeTraceSession = session,
                    **b_kwargs: Any,
                ) -> Any:
                    metadata = _orig(*b_args, **b_kwargs)
                    if _session._in_step and _session._current_attn_metadata is None:
                        _session._current_attn_metadata = metadata
                        if "common_attn_metadata" in b_kwargs:
                            _session._current_common_attn_metadata = b_kwargs[
                                "common_attn_metadata"
                            ]
                        elif len(b_args) >= 2:
                            _session._current_common_attn_metadata = b_args[1]
                    return metadata

                builder.build = _wrapped_build
                self._patched_builders.append((builder, orig_build))

            self._orig_execute_model = execute_model
            session = self

            @wraps(execute_model)
            def _wrapped_execute_model(
                *args: Any,
                _orig: Any = execute_model,
                _session: _WorkerDecodeTraceSession = session,
                **kwargs: Any,
            ) -> Any:
                scheduler_output = kwargs.get("scheduler_output")
                if scheduler_output is None and args:
                    scheduler_output = args[0]

                total_sched = getattr(scheduler_output, "total_num_scheduled_tokens", None)
                pre_scheduled = _extract_num_scheduled_tokens(scheduler_output)
                if (
                    scheduler_output is None
                    or (total_sched is not None and int(total_sched) == 0)
                    or (pre_scheduled is not None and sum(pre_scheduled.values()) == 0)
                ):
                    return _orig(*args, **kwargs)

                pre_prev = _extract_prev_computed_tokens(scheduler_output)
                _session._current_attn_metadata = None
                _session._current_common_attn_metadata = None
                _session._in_step = True
                try:
                    if _session._sync_fn is not None:
                        _session._sync_fn()
                    t0 = time.perf_counter()
                    result = _orig(*args, **kwargs)
                    if _session._sync_fn is not None:
                        _session._sync_fn()
                    step_time_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
                    assert _session.selected_group is not None
                    step_payload = _capture_worker_kv_step(
                        _session.worker,
                        scheduler_output,
                        pre_scheduled_tokens=pre_scheduled,
                        pre_prev_computed=pre_prev,
                        captured_attn_metadata=_session._current_attn_metadata,
                        captured_common_attn_metadata=_session._current_common_attn_metadata,
                        selected_group=_session.selected_group,
                        step_time_ms=step_time_ms,
                        timing_synchronized=_session._sync_fn is not None,
                    )
                    if step_payload is not None:
                        _session.steps.append(step_payload)
                    return result
                finally:
                    _session._in_step = False
                    _session._current_attn_metadata = None
                    _session._current_common_attn_metadata = None

            self.worker.execute_model = _wrapped_execute_model
        except BaseException:
            self.uninstall()
            raise

    def pop_steps(self) -> list[dict[str, Any]]:
        chunk = list(self.steps[self._pop_cursor :])
        self._pop_cursor = len(self.steps)
        return chunk

    def finish(self) -> dict[str, Any]:
        try:
            mem = self._read_peak_fn(self.memory_reset_before_run)
        finally:
            self.uninstall()
        group_summary = (
            self.selected_group.to_summary(total_groups=self.total_kv_cache_groups)
            if self.selected_group is not None
            else {}
        )
        return {
            "steps": list(self.steps),
            "attention_group": group_summary,
            "memory": {
                "peak_memory_bytes": mem.peak_memory_bytes,
                "memory_source": mem.memory_source,
                "device_verified": mem.device_verified,
                "memory_reset_before_run": mem.memory_reset_before_run,
                "worker_pid": mem.worker_pid,
            },
        }

    def uninstall(self) -> None:
        callbacks: list[Callable[[], None]] = []
        for builder, orig_build in self._patched_builders:
            callbacks.append(lambda _b=builder, _o=orig_build: setattr(_b, "build", _o))
        self._patched_builders.clear()
        if self._orig_execute_model is not None:
            orig_exec = self._orig_execute_model
            self._orig_execute_model = None
            callbacks.append(lambda _w=self.worker, _o=orig_exec: setattr(_w, "execute_model", _o))
        run_best_effort_cleanup(callbacks, label="worker decode trace uninstall")


def _worker_start_decode_baseline_trace(
    worker: Any,
    *,
    kv_cache_group_id: int | None = None,
) -> dict[str, Any]:
    """Top-level picklable worker RPC entrypoint to start KV/timing/memory capture."""

    existing = getattr(worker, _WORKER_TRACE_SESSION_ATTR, None)
    if existing is not None:
        existing.uninstall()
    session = _WorkerDecodeTraceSession(worker, kv_cache_group_id=kv_cache_group_id)
    session.install()
    setattr(worker, _WORKER_TRACE_SESSION_ATTR, session)
    assert session.selected_group is not None
    return {
        "worker_pid": os.getpid(),
        "memory_reset_before_run": session.memory_reset_before_run,
        "timing_synchronized": session._sync_fn is not None,
        "attention_group": session.selected_group.to_summary(
            total_groups=session.total_kv_cache_groups
        ),
    }


def _worker_pop_decode_baseline_steps(worker: Any) -> list[dict[str, Any]]:
    """Top-level picklable worker RPC entrypoint to pop newly recorded step traces."""

    session = getattr(worker, _WORKER_TRACE_SESSION_ATTR, None)
    if session is None:
        raise RuntimeError("no active decode baseline trace session on worker")
    return session.pop_steps()


def _worker_finish_decode_baseline_trace(worker: Any) -> dict[str, Any]:
    """Top-level picklable worker RPC entrypoint to stop capture and return traces + memory."""

    session = getattr(worker, _WORKER_TRACE_SESSION_ATTR, None)
    if session is None:
        raise RuntimeError("no active decode baseline trace session on worker")
    try:
        return session.finish()
    finally:
        if getattr(worker, _WORKER_TRACE_SESSION_ATTR, None) is session:
            delattr(worker, _WORKER_TRACE_SESSION_ATTR)


class VllmAscendDecodeBaselineWorkerExtension:
    """Optional vLLM ``worker_extension_cls`` exposing string-RPC trace methods.

    Useful when vLLM V1 multiprocessing disables callable ``collective_rpc``
    (``VLLM_ALLOW_INSECURE_SERIALIZATION=0``).
    """

    def rlk_start_decode_baseline_trace(
        self,
        *,
        kv_cache_group_id: int | None = None,
    ) -> dict[str, Any]:
        return _worker_start_decode_baseline_trace(self, kv_cache_group_id=kv_cache_group_id)

    def rlk_pop_decode_baseline_steps(self) -> list[dict[str, Any]]:
        return _worker_pop_decode_baseline_steps(self)

    def rlk_finish_decode_baseline_trace(self) -> dict[str, Any]:
        return _worker_finish_decode_baseline_trace(self)


def _discover_in_process_worker(llm: Any) -> Any | None:
    candidates = [
        getattr(llm, "worker", None),
        getattr(llm, "driver_worker", None),
    ]
    engine = getattr(llm, "llm_engine", llm)
    model_executor = getattr(engine, "model_executor", None)
    if model_executor is not None:
        candidates.append(getattr(model_executor, "driver_worker", None))
    engine_core_client = getattr(engine, "engine_core", None)
    inner_core = getattr(engine_core_client, "engine_core", engine_core_client)
    core_executor = getattr(inner_core, "model_executor", None)
    if core_executor is not None:
        candidates.append(getattr(core_executor, "driver_worker", None))
    for candidate in candidates:
        if candidate is not None and callable(getattr(candidate, "execute_model", None)):
            return candidate
    return None


class _WorkerTraceRPCClient:
    """Dispatch trace start/pop/finish to the single TP=1/EP=1 vLLM worker."""

    def __init__(self, llm: Any, worker: Any | None = None) -> None:
        self._worker = worker
        self._collective_rpc: Callable[..., Any] | None = None
        self._use_extension_method_names: bool = False

        if self._worker is None:
            rpc = getattr(llm, "collective_rpc", None)
            if not callable(rpc):
                engine = getattr(llm, "llm_engine", None)
                rpc = getattr(engine, "collective_rpc", None)
            if callable(rpc):
                self._collective_rpc = rpc
            else:
                self._worker = _discover_in_process_worker(llm)

        if self._worker is None and self._collective_rpc is None:
            raise RuntimeError(
                "cannot attach worker KV/memory collector: vLLM engine exposes neither "
                "collective_rpc(...) nor an in-process worker with execute_model(...)"
            )

    def _unwrap_single_rank(self, result: Any) -> Any:
        if isinstance(result, list):
            if len(result) != 1:
                raise RuntimeError(
                    "ordinary Ascend MoE decode baseline requires exactly 1 worker "
                    f"(TP=1/EP=1), got {len(result)} worker RPC results"
                )
            return result[0]
        return result

    def _call(
        self,
        fn: Callable[..., Any],
        method_name: str,
        *,
        kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        call_kwargs = dict(kwargs) if kwargs else {}
        if self._worker is not None:
            return fn(self._worker, **call_kwargs)
        assert self._collective_rpc is not None

        def _invoke(target: Any) -> Any:
            if call_kwargs:
                return self._collective_rpc(target, kwargs=call_kwargs)
            return self._collective_rpc(target)

        if self._use_extension_method_names:
            raw = _invoke(method_name)
            return self._unwrap_single_rank(raw)
        try:
            raw = _invoke(fn)
        except Exception as primary_exc:
            try:
                raw = _invoke(method_name)
            except Exception as fallback_exc:
                raise RuntimeError(
                    "worker collective_rpc failed for decode baseline trace collector "
                    f"(callable error: {primary_exc}; extension method error: {fallback_exc}). "
                    "Either enable VLLM_ALLOW_INSECURE_SERIALIZATION=1 / "
                    "VLLM_ENABLE_V1_MULTIPROCESSING=0, or pass "
                    "worker_extension_cls="
                    "'rl_engine.integrations.engines.rollout.vllm.moe_decode_baseline."
                    "VllmAscendDecodeBaselineWorkerExtension'."
                ) from fallback_exc
            self._use_extension_method_names = True
            return self._unwrap_single_rank(raw)
        return self._unwrap_single_rank(raw)

    def start(self, *, kv_cache_group_id: int | None = None) -> dict[str, Any]:
        kwargs = (
            {"kv_cache_group_id": int(kv_cache_group_id)}
            if kv_cache_group_id is not None
            else None
        )
        return dict(
            self._call(
                _worker_start_decode_baseline_trace,
                "rlk_start_decode_baseline_trace",
                kwargs=kwargs,
            )
        )

    def pop_steps(self) -> list[dict[str, Any]]:
        raw = self._call(_worker_pop_decode_baseline_steps, "rlk_pop_decode_baseline_steps")
        return list(raw)

    def finish(self) -> dict[str, Any]:
        return dict(
            self._call(_worker_finish_decode_baseline_trace, "rlk_finish_decode_baseline_trace")
        )


_VLLM_INTERNAL_ID_SUFFIX_RE = re.compile(r"[0-9a-fA-F]{8}")


class _EngineRequestIdMapper:
    """Capture external -> internal request_id mappings as requests enter vLLM.

    vLLM 0.18.0 appends an 8-hex-character random suffix to ``request_id`` in
    ``Processor.process_inputs`` so the worker sees internal IDs (e.g.
    ``0-ab12cd34``) while ``RequestOutput`` returns the external ID (``0``).
    """

    def __init__(self, llm: Any) -> None:
        self._llm = llm
        self.external_to_internal: dict[str, str] = {}
        self._restores: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> _EngineRequestIdMapper:
        engine = getattr(self._llm, "llm_engine", self._llm)
        processor = getattr(engine, "processor", None) or getattr(self._llm, "processor", None)
        if processor is not None and callable(getattr(processor, "process_inputs", None)):
            orig_process = processor.process_inputs
            mapper = self

            @wraps(orig_process)
            def _wrapped_process_inputs(*args: Any, **kwargs: Any) -> Any:
                ext_id = kwargs.get("request_id")
                if ext_id is None and args and isinstance(args[0], str):
                    ext_id = args[0]
                res = orig_process(*args, **kwargs)
                internal_id: str | None = None
                if hasattr(res, "request_id"):
                    raw_int = getattr(res, "request_id", None)
                    if raw_int is not None:
                        internal_id = str(raw_int)
                elif isinstance(res, tuple):
                    for item in res:
                        raw_int = getattr(item, "request_id", None)
                        if raw_int is not None:
                            internal_id = str(raw_int)
                            break
                if ext_id is not None and internal_id:
                    mapper.external_to_internal[str(ext_id)] = internal_id
                return res

            processor.process_inputs = _wrapped_process_inputs
            self._restores.append((processor, "process_inputs", orig_process))

        out_proc = getattr(engine, "output_processor", None) or getattr(
            self._llm, "output_processor", None
        )
        if out_proc is not None and callable(getattr(out_proc, "add_request", None)):
            orig_add = out_proc.add_request
            mapper = self

            @wraps(orig_add)
            def _wrapped_out_add(*args: Any, **kwargs: Any) -> Any:
                req = kwargs.get("request")
                if req is None and args:
                    req = args[0]
                if req is not None:
                    internal_id = getattr(req, "request_id", None)
                    ext_id = getattr(req, "external_req_id", None) or getattr(
                        req, "external_request_id", None
                    )
                    if ext_id is not None and internal_id is not None:
                        mapper.external_to_internal.setdefault(str(ext_id), str(internal_id))
                return orig_add(*args, **kwargs)

            out_proc.add_request = _wrapped_out_add
            self._restores.append((out_proc, "add_request", orig_add))

        return self

    def __exit__(self, *_exc: object) -> None:
        restores = list(self._restores)
        self._restores.clear()
        run_best_effort_cleanup(
            [
                lambda _obj=obj, _attr=attr_name, _orig=orig: setattr(_obj, _attr, _orig)
                for obj, attr_name, orig in restores
            ],
            label="engine request-id mapper restore",
        )


def _resolve_worker_request_ids(
    external_request_ids: Sequence[str],
    step0_worker_ids: Sequence[str],
    captured_mapping: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Map external output request IDs to the worker's internal request IDs on prefill.

    Uses the exact engine-captured ``external -> internal`` mapping when
    available; otherwise falls back to exact match or unambiguous vLLM 0.18.0
    ``<external_id>-<8-hex>`` bijection on step 0. Subsequent decode steps must
    match these resolved internal worker IDs by exact string equality.
    """

    ext_ids = tuple(str(r) for r in external_request_ids)
    worker_ids = tuple(str(r) for r in step0_worker_ids)
    if len(worker_ids) != len(ext_ids) or len(set(worker_ids)) != len(ext_ids):
        raise RuntimeError(
            f"prefill worker request_ids={worker_ids!r} do not match external "
            f"request_ids={ext_ids!r}"
        )

    mapping = dict(captured_mapping) if captured_mapping else {}
    if all(ext in mapping for ext in ext_ids):
        resolved = tuple(str(mapping[ext]) for ext in ext_ids)
        if len(set(resolved)) != len(ext_ids) or set(resolved) != set(worker_ids):
            raise RuntimeError(
                f"engine external->internal request_id mapping {resolved!r} does not "
                f"match prefill worker request_ids={worker_ids!r}"
            )
        return resolved

    if set(worker_ids) == set(ext_ids):
        return ext_ids

    resolved_list: list[str] = []
    used: set[str] = set()
    for ext in ext_ids:
        if ext in mapping and mapping[ext] in worker_ids:
            candidates = [mapping[ext]]
        elif ext in worker_ids:
            candidates = [ext]
        else:
            prefix = f"{ext}-"
            candidates = [
                wid
                for wid in worker_ids
                if wid.startswith(prefix)
                and _VLLM_INTERNAL_ID_SUFFIX_RE.fullmatch(wid[len(prefix) :]) is not None
            ]
        if len(candidates) != 1:
            raise RuntimeError(
                f"could not uniquely map external request_id={ext!r} to prefill "
                f"worker request_ids={worker_ids!r} (matches={candidates!r})"
            )
        chosen = candidates[0]
        if chosen in used:
            raise RuntimeError(
                f"ambiguous mapping: worker request_id={chosen!r} matched multiple "
                f"external request_ids={ext_ids!r}"
            )
        used.add(chosen)
        resolved_list.append(chosen)

    if used != set(worker_ids):
        raise RuntimeError(
            f"prefill worker request_ids={worker_ids!r} had unmapped entries for "
            f"external request_ids={ext_ids!r}"
        )
    return tuple(resolved_list)


def _deserialize_worker_step_trace(
    step_index: int, payload: Mapping[str, Any]
) -> WorkerKVStepTrace:
    req_ids = tuple(str(r) for r in payload["request_ids"])
    bt = torch.tensor(payload["block_tables"], dtype=torch.int32)
    padded = payload.get("padded_seq_len_upper_bound")
    slot_map = payload.get("slot_mapping")
    raw_gid = payload.get("kv_cache_group_id")
    raw_gname = payload.get("attention_group_name")
    kv_state = PagedKVStepState(
        phase=str(payload["phase"]),
        block_tables=bt,
        actual_seq_lens=tuple(int(v) for v in payload["actual_seq_lens"]),
        query_lens=tuple(int(v) for v in payload["query_lens"]),
        cache_positions=tuple(int(v) for v in payload["cache_positions"]),
        block_size=int(payload["block_size"]),
        num_blocks=int(payload["num_blocks"]),
        padded_seq_len_upper_bound=(
            tuple(int(v) for v in padded) if padded is not None else None
        ),
        request_ids=req_ids,
        slot_mapping=tuple(int(v) for v in slot_map) if slot_map is not None else None,
        kv_cache_group_id=int(raw_gid) if raw_gid is not None else None,
        attention_group_name=str(raw_gname) if raw_gname is not None else None,
    )
    return WorkerKVStepTrace(
        step_index=step_index,
        request_ids=req_ids,
        kv_state=kv_state,
        step_time_ms=float(payload.get("step_time_ms", 0.0)),
        timing_synchronized=bool(payload.get("timing_synchronized", False)),
    )


def _deserialize_worker_memory(payload: Mapping[str, Any] | None) -> WorkerMemorySnapshot:
    if not isinstance(payload, Mapping):
        return WorkerMemorySnapshot(
            peak_memory_bytes=None,
            memory_source="worker_memory_unverified",
            device_verified=False,
            memory_reset_before_run=False,
            worker_pid=None,
        )
    raw_peak = payload.get("peak_memory_bytes")
    raw_pid = payload.get("worker_pid")
    return WorkerMemorySnapshot(
        peak_memory_bytes=int(raw_peak) if raw_peak is not None else None,
        memory_source=str(payload.get("memory_source", "worker_memory_unverified")),
        device_verified=bool(payload.get("device_verified", False)),
        memory_reset_before_run=bool(payload.get("memory_reset_before_run", False)),
        worker_pid=int(raw_pid) if raw_pid is not None else None,
    )


def _align_worker_step_to_request_ids(
    trace: WorkerKVStepTrace,
    expected_request_ids: Sequence[str],
) -> WorkerKVStepTrace:
    """Verify exact request-ID membership and reorder step metadata to prompt order."""

    expected = tuple(str(r) for r in expected_request_ids)
    actual = trace.request_ids
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise RuntimeError(
            f"step {trace.step_index} worker request_ids={actual!r} do not match "
            f"persistent request_ids={expected!r}"
        )
    if actual == expected:
        return trace

    index_by_id = {rid: idx for idx, rid in enumerate(actual)}
    order = [index_by_id[rid] for rid in expected]
    kv = trace.kv_state
    reordered_bt = kv.block_tables.index_select(0, torch.tensor(order, dtype=torch.long))
    reordered_slot_mapping: tuple[int, ...] | None = None
    if kv.slot_mapping is not None:
        starts: list[int] = [0]
        for q_len in kv.query_lens:
            starts.append(starts[-1] + int(q_len))
        aligned_slots: list[int] = []
        for idx in order:
            aligned_slots.extend(kv.slot_mapping[starts[idx] : starts[idx + 1]])
        reordered_slot_mapping = tuple(aligned_slots)

    aligned_kv = PagedKVStepState(
        phase=kv.phase,
        block_tables=reordered_bt,
        actual_seq_lens=tuple(kv.actual_seq_lens[i] for i in order),
        query_lens=tuple(kv.query_lens[i] for i in order),
        cache_positions=tuple(kv.cache_positions[i] for i in order),
        block_size=kv.block_size,
        num_blocks=kv.num_blocks,
        padded_seq_len_upper_bound=(
            tuple(kv.padded_seq_len_upper_bound[i] for i in order)
            if kv.padded_seq_len_upper_bound is not None
            else None
        ),
        request_ids=expected,
        slot_mapping=reordered_slot_mapping,
        kv_cache_group_id=kv.kv_cache_group_id,
        attention_group_name=kv.attention_group_name,
    )
    return WorkerKVStepTrace(
        step_index=trace.step_index,
        request_ids=expected,
        kv_state=aligned_kv,
        step_time_ms=trace.step_time_ms,
        timing_synchronized=trace.timing_synchronized,
    )


def _extract_vllm_token_and_logprob_at(request_output: Any, token_index: int) -> tuple[int, float]:
    outputs = getattr(request_output, "outputs", None)
    if not outputs:
        raise RuntimeError("vLLM RequestOutput is missing completion outputs")
    completion = outputs[0]
    token_ids = getattr(completion, "token_ids", None)
    if token_ids is None or len(token_ids) <= token_index:
        raise RuntimeError(
            f"vLLM CompletionOutput has {0 if token_ids is None else len(token_ids)} tokens, "
            f"needed index {token_index}"
        )
    tok = int(token_ids[token_index])
    logprobs_seq = getattr(completion, "logprobs", None)
    if (
        logprobs_seq is None
        or len(logprobs_seq) <= token_index
        or not isinstance(logprobs_seq[token_index], Mapping)
    ):
        raise RuntimeError(
            "vLLM CompletionOutput is missing target logprobs (expected SamplingParams(logprobs=1))"
        )
    entry = logprobs_seq[token_index].get(tok)
    if entry is None:
        raise RuntimeError(
            f"vLLM logprobs map at step {token_index} is missing generated token_id={tok}"
        )
    raw_lp = entry.logprob if hasattr(entry, "logprob") else entry
    return tok, float(raw_lp)


def _extract_vllm_request_tokens_and_logprobs(
    request_output: Any,
    expected_tokens: int,
) -> tuple[str, tuple[int, ...], tuple[float, ...]]:
    req_id = getattr(request_output, "request_id", None)
    if req_id is None or not str(req_id).strip():
        raise RuntimeError("vLLM RequestOutput is missing non-empty request_id")
    outputs = getattr(request_output, "outputs", None)
    if not outputs:
        raise RuntimeError(f"vLLM RequestOutput {req_id!r} is missing completion outputs")
    completion = outputs[0]
    token_ids = getattr(completion, "token_ids", None)
    if token_ids is None or len(token_ids) != expected_tokens:
        raise RuntimeError(
            f"vLLM request {req_id!r} produced "
            f"{0 if token_ids is None else len(token_ids)} tokens, "
            f"expected max_new_tokens={expected_tokens} (check ignore_eos=True)"
        )
    tokens: list[int] = []
    logprobs: list[float] = []
    for idx in range(expected_tokens):
        tok, lp = _extract_vllm_token_and_logprob_at(request_output, idx)
        if not math.isfinite(lp):
            raise RuntimeError(
                f"non-finite target logprob for request {req_id!r} step={idx}: {lp}"
            )
        tokens.append(tok)
        logprobs.append(lp)
    return str(req_id), tuple(tokens), tuple(logprobs)


def _default_vllm_sampling_params(config: OrdinaryMoEDecodeConfig) -> Any:
    from vllm import SamplingParams

    return SamplingParams(
        max_tokens=config.max_new_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        logprobs=1,
        seed=config.seed,
        ignore_eos=True,
    )


def _validate_vllm_sampling_params(params: Any, config: OrdinaryMoEDecodeConfig) -> None:
    raw_max_tokens = (
        params.get("max_tokens")
        if isinstance(params, Mapping)
        else getattr(params, "max_tokens", None)
    )
    if raw_max_tokens is not None and int(raw_max_tokens) != config.max_new_tokens:
        raise ValueError(
            f"ordinary decode baseline requires a single multi-token request with "
            f"max_tokens={config.max_new_tokens}, got max_tokens={raw_max_tokens}"
        )


def _add_request_to_engine(
    engine: Any,
    request_id: str,
    prompt_token_ids: Sequence[int],
    params: Any,
) -> None:
    prompt_payload = {"prompt_token_ids": [int(tok) for tok in prompt_token_ids]}
    try:
        engine.add_request(request_id, prompt_payload, params)
    except TypeError:
        engine.add_request(request_id=request_id, prompt=prompt_payload, params=params)


def build_vllm_ordinary_decode_step_fn(
    llm_engine: Any,
    config: OrdinaryMoEDecodeConfig,
    *,
    worker: Any | None = None,
    kv_cache_group_id: int | None = None,
    sampling_params_factory: Callable[[OrdinaryMoEDecodeConfig], Any] | None = None,
    request_id_prefix: str = "moe-decode-baseline",
) -> Callable[[str, int, Sequence[Sequence[int]]], DecodeStepOutput]:
    """Build a persistent-request ``step_fn`` over a vLLM ``LLMEngine`` + worker hook.

    Submits each prompt **once** during prefill with ``max_tokens=config.max_new_tokens``
    and advances the exact same ``request_id``s via ``llm_engine.step()`` on every
    subsequent decode step, reading live per-step KV metadata directly from the
    executing worker.
    """

    if not callable(getattr(llm_engine, "add_request", None)) or not callable(
        getattr(llm_engine, "step", None)
    ):
        raise TypeError(
            "build_vllm_ordinary_decode_step_fn requires a vLLM LLMEngine exposing "
            "add_request(...) and step(...); for vllm.LLM use "
            "run_vllm_ordinary_moe_decode_baseline(...) instead of repeated generate(max_tokens=1)"
        )

    make_params = (
        sampling_params_factory
        if sampling_params_factory is not None
        else _default_vllm_sampling_params
    )
    rpc = _WorkerTraceRPCClient(llm_engine, worker=worker)
    active_external_ids: list[str] = []
    active_worker_ids: list[str] = []
    captured_id_map: dict[str, str] = {}
    session_started = False
    last_memory_snapshot: list[WorkerMemorySnapshot] = []

    def _finish() -> WorkerMemorySnapshot:
        nonlocal session_started
        if not session_started:
            return (
                last_memory_snapshot[-1]
                if last_memory_snapshot
                else WorkerMemorySnapshot(
                    peak_memory_bytes=None,
                    memory_source="worker_memory_unverified",
                    device_verified=False,
                    memory_reset_before_run=False,
                    worker_pid=None,
                )
            )
        session_started = False
        result = rpc.finish()
        snap = _deserialize_worker_memory(result.get("memory"))
        last_memory_snapshot.clear()
        last_memory_snapshot.append(snap)
        return snap

    def step_fn(
        phase: str,
        step_idx: int,
        step_inputs: Sequence[Sequence[int]],
    ) -> DecodeStepOutput:
        nonlocal session_started
        if phase == "prefill":
            if session_started:
                _finish()
            active_external_ids.clear()
            active_worker_ids.clear()
            captured_id_map.clear()
            params = make_params(config)
            _validate_vllm_sampling_params(params, config)
            rpc.start(kv_cache_group_id=kv_cache_group_id)
            session_started = True
            with _EngineRequestIdMapper(llm_engine) as id_mapper:
                for req_idx, seq in enumerate(step_inputs):
                    req_id = f"{request_id_prefix}-{req_idx}"
                    active_external_ids.append(req_id)
                    _add_request_to_engine(llm_engine, req_id, seq, params)
            captured_id_map.update(id_mapper.external_to_internal)
        else:
            if not session_started or len(step_inputs) != len(active_external_ids):
                raise ValueError(
                    "decode step requires an active prefilled batch of matching size"
                )
            for seq in step_inputs:
                if len(seq) != 1:
                    raise ValueError(
                        f"ordinary decode step expects 1 token per request, got {len(seq)}"
                    )

        step_outputs = llm_engine.step()
        worker_steps = rpc.pop_steps()
        if len(worker_steps) != 1:
            raise RuntimeError(
                f"expected exactly 1 worker execute_model step for engine step {step_idx}, "
                f"captured {len(worker_steps)}"
            )
        raw_trace = _deserialize_worker_step_trace(step_idx, worker_steps[0])
        if phase == "prefill":
            resolved = _resolve_worker_request_ids(
                active_external_ids,
                raw_trace.request_ids,
                captured_mapping=captured_id_map,
            )
            active_worker_ids.extend(resolved)
        trace = _align_worker_step_to_request_ids(raw_trace, active_worker_ids)

        by_req_id = {str(getattr(out, "request_id", "")): out for out in step_outputs}
        tokens: list[int] = []
        logprobs: list[float] = []
        for req_id in active_external_ids:
            req_out = by_req_id.get(req_id)
            if req_out is None:
                raise RuntimeError(
                    f"LLMEngine.step() at step {step_idx} did not emit output for {req_id!r}"
                )
            tok, lp = _extract_vllm_token_and_logprob_at(req_out, step_idx)
            tokens.append(tok)
            logprobs.append(lp)

        if step_idx == config.max_new_tokens - 1:
            _finish()

        return DecodeStepOutput(
            token_ids=tuple(tokens),
            target_logprobs=tuple(logprobs),
            kv_state=trace.kv_state,
        )

    def _memory_probe() -> tuple[int | None, str, bool]:
        snap = _finish()
        return snap.peak_memory_bytes, snap.memory_source, snap.device_verified

    step_fn.finish = _finish  # type: ignore[attr-defined]
    step_fn.close = _finish  # type: ignore[attr-defined]
    step_fn.memory_probe = _memory_probe  # type: ignore[attr-defined]
    return step_fn


def _drive_vllm_persistent_requests(
    llm: Any,
    prompts: tuple[tuple[int, ...], ...],
    params: Any,
    *,
    request_id_prefix: str = "moe-decode-baseline",
) -> list[Any]:
    """Execute one persistent multi-token generation over ``vllm.LLM`` or ``LLMEngine``."""

    generate_fn = getattr(llm, "generate", None)
    if callable(generate_fn):
        prompt_dicts = [{"prompt_token_ids": list(seq)} for seq in prompts]
        try:
            outputs = generate_fn(prompt_dicts, sampling_params=params, use_tqdm=False)
        except TypeError:
            outputs = generate_fn(prompt_dicts, sampling_params=params)
        return list(outputs)

    add_request_fn = getattr(llm, "add_request", None)
    step_fn = getattr(llm, "step", None)
    has_unfinished_fn = getattr(llm, "has_unfinished_requests", None)
    if callable(add_request_fn) and callable(step_fn) and callable(has_unfinished_fn):
        req_ids = [f"{request_id_prefix}-{idx}" for idx in range(len(prompts))]
        for req_id, seq in zip(req_ids, prompts, strict=True):
            _add_request_to_engine(llm, req_id, seq, params)
        finished_by_id: dict[str, Any] = {}
        while has_unfinished_fn():
            for out in step_fn():
                rid = str(getattr(out, "request_id", ""))
                if getattr(out, "finished", False) or rid in req_ids:
                    finished_by_id[rid] = out
        missing = [rid for rid in req_ids if rid not in finished_by_id]
        if missing:
            raise RuntimeError(f"vLLM LLMEngine finished without outputs for {missing!r}")
        return [finished_by_id[rid] for rid in req_ids]

    raise TypeError(
        "vLLM entrypoint expects an LLM exposing generate(...) or an LLMEngine exposing "
        "add_request(...), step(...), and has_unfinished_requests()"
    )


def run_vllm_ordinary_moe_decode_baseline(
    llm: Any,
    config: OrdinaryMoEDecodeConfig,
    prompt_token_ids: Sequence[Sequence[int]],
    *,
    worker: Any | None = None,
    kv_cache_group_id: int | None = None,
    integration: VllmIntegration | None = None,
    model: Any | None = None,
    projection_counter: ProjectionExecutionCounter | None = None,
    sampling_params_factory: Callable[[OrdinaryMoEDecodeConfig], Any] | None = None,
    memory_probe: Callable[[], tuple[int | None, str, bool]] | None = None,
) -> OrdinaryMoEDecodeBaselineReport:
    """Single-rank vLLM-Ascend entrypoint producing the Task 47 baseline report.

    Submits each prompt **once** with ``max_tokens=config.max_new_tokens`` so a
    single persistent request executes 1 prefill step followed by
    ``max_new_tokens - 1`` single-token KV-cached decode steps. Maps external
    ``RequestOutput.request_id`` values to vLLM's internal worker request IDs
    (including vLLM 0.18.0's 8-hex random suffix), verifies exact internal-ID
    continuity across steps, selects the target full-attention KV cache group
    on hybrid models, and reads live KV metadata, synchronized per-step timings,
    and peak NPU memory inside the worker process.
    """

    if not prompt_token_ids:
        raise ValueError("prompt_token_ids must contain at least one request")
    if integration is not None:
        validate_ascend_decode_plan_config(config, integration.plan)
    prompts = tuple(tuple(int(tok) for tok in seq) for seq in prompt_token_ids)
    for req_idx, seq in enumerate(prompts):
        if not seq:
            raise ValueError(f"prompt_token_ids[{req_idx}] must be non-empty")
    batch_size = len(prompts)
    prompt_lengths = tuple(len(seq) for seq in prompts)

    make_params = (
        sampling_params_factory
        if sampling_params_factory is not None
        else _default_vllm_sampling_params
    )
    params = make_params(config)
    _validate_vllm_sampling_params(params, config)

    rpc = _WorkerTraceRPCClient(llm, worker=worker)
    rpc.start(kv_cache_group_id=kv_cache_group_id)
    worker_result: dict[str, Any] | None = None
    captured_id_map: dict[str, str] = {}
    try:
        with _EngineRequestIdMapper(llm) as id_mapper:
            request_outputs = _drive_vllm_persistent_requests(llm, prompts, params)
        captured_id_map = dict(id_mapper.external_to_internal)
    finally:
        worker_result = rpc.finish()

    if len(request_outputs) != batch_size:
        raise RuntimeError(
            f"vLLM returned {len(request_outputs)} outputs for {batch_size} requests"
        )

    request_ids_list: list[str] = []
    generated_per_req: list[tuple[int, ...]] = []
    logprobs_per_req: list[tuple[float, ...]] = []
    for req_out in request_outputs:
        rid, toks, lps = _extract_vllm_request_tokens_and_logprobs(req_out, config.max_new_tokens)
        request_ids_list.append(rid)
        generated_per_req.append(toks)
        logprobs_per_req.append(lps)
    expected_external_ids = tuple(request_ids_list)
    if len(set(expected_external_ids)) != batch_size:
        raise RuntimeError(f"vLLM returned duplicate request_ids: {expected_external_ids!r}")

    assert worker_result is not None
    raw_steps = list(worker_result.get("steps", ()))
    if len(raw_steps) != config.max_new_tokens:
        raise RuntimeError(
            f"expected exactly {config.max_new_tokens} worker execute_model steps "
            f"(1 prefill + {config.max_new_tokens - 1} decode), captured {len(raw_steps)}"
        )

    step0_raw = _deserialize_worker_step_trace(0, raw_steps[0])
    expected_worker_ids = _resolve_worker_request_ids(
        expected_external_ids,
        step0_raw.request_ids,
        captured_mapping=captured_id_map,
    )

    prev_seq_lens = [0] * batch_size
    records: list[DecodeStepRecord] = []
    prefill_time_ms = 0.0
    decode_time_ms = 0.0
    all_steps_synchronized = True
    verified_group_id: int | None = None

    for step_idx, raw_step in enumerate(raw_steps):
        expected_phase = "prefill" if step_idx == 0 else "decode"
        deserialized = step0_raw if step_idx == 0 else _deserialize_worker_step_trace(
            step_idx, raw_step
        )
        trace = _align_worker_step_to_request_ids(deserialized, expected_worker_ids)
        kv_state = trace.kv_state
        if kv_state.phase != expected_phase:
            raise ValueError(
                f"step {step_idx} worker observed phase={kv_state.phase!r}, "
                f"expected {expected_phase!r}"
            )
        if kv_state.block_size != config.block_size:
            raise ValueError(
                f"step {step_idx} kv_state.block_size={kv_state.block_size} != "
                f"config.block_size={config.block_size}"
            )
        if step_idx == 0:
            verified_group_id = kv_state.kv_cache_group_id
        elif kv_state.kv_cache_group_id != verified_group_id:
            raise RuntimeError(
                f"step {step_idx} kv_cache_group_id={kv_state.kv_cache_group_id} != "
                f"prefill kv_cache_group_id={verified_group_id}"
            )

        expected_q_lens = prompt_lengths if step_idx == 0 else tuple(1 for _ in range(batch_size))
        validate_paged_kv_step(
            kv_state,
            expected_prev_seq_lens=prev_seq_lens,
            expected_query_lens=expected_q_lens,
            expected_request_ids=expected_worker_ids,
            graph_mode=config.graph_mode,
        )

        step_tokens = tuple(generated_per_req[i][step_idx] for i in range(batch_size))
        step_logprobs = tuple(logprobs_per_req[i][step_idx] for i in range(batch_size))
        for i in range(batch_size):
            prev_seq_lens[i] = int(kv_state.actual_seq_lens[i])

        if expected_phase == "prefill":
            prefill_time_ms += trace.step_time_ms
        else:
            decode_time_ms += trace.step_time_ms
        if not trace.timing_synchronized:
            all_steps_synchronized = False

        records.append(
            DecodeStepRecord(
                step_index=step_idx,
                phase=expected_phase,
                token_ids=step_tokens,
                target_logprobs=step_logprobs,
                cache_positions=kv_state.cache_positions,
                actual_seq_lens=kv_state.actual_seq_lens,
                step_time_ms=trace.step_time_ms,
                request_ids=expected_external_ids,
                worker_request_ids=expected_worker_ids,
                query_lens=kv_state.query_lens,
                kv_cache_group_id=kv_state.kv_cache_group_id,
            )
        )

    hook_summary, projection_counts, operator_routing = _verify_integration_and_projections(
        integration=integration,
        model=model,
        projection_counter=projection_counter,
        allow_unbound_linear_attention=config.allow_unbound_linear_attention,
    )

    worker_mem = _deserialize_worker_memory(worker_result.get("memory"))
    if memory_probe is not None:
        peak_mem, mem_source, device_verified = memory_probe()
        mem_reset_done = worker_mem.memory_reset_before_run
        worker_pid = worker_mem.worker_pid
    else:
        peak_mem = worker_mem.peak_memory_bytes
        mem_source = worker_mem.memory_source
        device_verified = worker_mem.device_verified
        mem_reset_done = worker_mem.memory_reset_before_run
        worker_pid = worker_mem.worker_pid

    raw_attn_group = worker_result.get("attention_group")
    attention_group_summary = (
        dict(raw_attn_group) if isinstance(raw_attn_group, Mapping) else {}
    )
    if verified_group_id is None and "kv_cache_group_id" in attention_group_summary:
        raw_gid = attention_group_summary["kv_cache_group_id"]
        verified_group_id = int(raw_gid) if raw_gid is not None else None

    total_time_ms = prefill_time_ms + decode_time_ms
    prefill_tokens = sum(prompt_lengths)
    decode_tokens = batch_size * max(0, config.max_new_tokens - 1)
    prefill_tps = (
        (prefill_tokens / (prefill_time_ms / 1000.0)) if prefill_time_ms > 0.0 else 0.0
    )
    decode_tps = (
        (decode_tokens / (decode_time_ms / 1000.0)) if decode_time_ms > 0.0 else 0.0
    )

    perf = BaselinePerformanceRecord(
        prefill_time_ms=prefill_time_ms,
        decode_time_ms=decode_time_ms,
        total_time_ms=total_time_ms,
        prefill_tokens=prefill_tokens,
        decode_tokens=decode_tokens,
        prefill_tokens_per_s=prefill_tps,
        decode_tokens_per_s=decode_tps,
        peak_memory_bytes=peak_mem,
        memory_source=mem_source,
        device_verified=device_verified,
        timing_synchronized=all_steps_synchronized and bool(records),
        memory_reset_before_run=mem_reset_done,
        worker_pid=worker_pid,
    )

    return OrdinaryMoEDecodeBaselineReport(
        schema_version=BASELINE_SCHEMA_VERSION,
        config=config,
        prompt_lengths=prompt_lengths,
        generated_token_ids=tuple(generated_per_req),
        target_logprobs=tuple(logprobs_per_req),
        steps=tuple(records),
        performance=perf,
        projection_counts=projection_counts,
        hook_summary=hook_summary,
        operator_routing=operator_routing,
        request_ids=expected_external_ids,
        worker_request_ids=expected_worker_ids,
        kv_cache_group_id=verified_group_id,
        attention_group_summary=attention_group_summary,
    )


def _validate_extra_compilation_and_additional_config(
    extra_kwargs: Mapping[str, Any],
) -> None:
    """Reject graph-capture or megamoe/FUSED_MC2 overrides prohibited by PR #916."""

    comp_cfg = extra_kwargs.get("compilation_config")
    if comp_cfg is not None:
        mode = (
            comp_cfg.get("cudagraph_mode")
            if isinstance(comp_cfg, Mapping)
            else getattr(comp_cfg, "cudagraph_mode", None)
        )
        mode_name = getattr(mode, "name", mode)
        if mode_name not in (None, "", "NONE", "none", 0):
            raise ValueError(
                "deterministic Ascend MoE rollout requires enforce_eager=True "
                f"and no graph capture (got cudagraph_mode={mode_name!r})"
            )

    if extra_kwargs.get("enable_fused_mc2"):
        raise ValueError(
            "ordinary MoE decode baseline forbids enable_fused_mc2=True "
            "(vllm-ascend megamoe unbound *_weight_list is unsupported by PR #916)"
        )
    add_cfg = extra_kwargs.get("additional_config")
    if add_cfg is not None:
        for flag in ("enable_fused_mc2", "enable_megamoe", "megamoe"):
            val = (
                add_cfg.get(flag)
                if isinstance(add_cfg, Mapping)
                else getattr(add_cfg, flag, None)
            )
            if val:
                raise ValueError(
                    f"ordinary MoE decode baseline forbids additional_config.{flag} "
                    "(vllm-ascend megamoe unbound *_weight_list is unsupported by PR #916)"
                )


def build_vllm_llm_kwargs(
    config: OrdinaryMoEDecodeConfig,
    *,
    model_path: str | None = None,
    max_model_len: int | None = None,
    gpu_memory_utilization: float = 0.9,
    dtype: str = "bfloat16",
    trust_remote_code: bool = True,
    extra_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build vLLM ``LLM(...)`` kwargs honoring Task 47 and PR #916 guards.

    Enforces ``enforce_eager=True`` (matching PR #916's fail-closed ACL/NPUGraph
    capture guard), wires ``VllmAscendDecodeBaselineWorkerExtension``, and
    rejects speculative, P/D, EP, graph-capture, and megamoe/FUSED_MC2 overrides.
    """

    if config.graph_mode != "eager":
        raise ValueError(
            "deterministic Ascend MoE rollout requires graph_mode='eager' "
            f"(enforce_eager=True), got graph_mode={config.graph_mode!r}; "
            "ACL/NPUGraph capture is unsupported by PR #916"
        )
    if not math.isfinite(gpu_memory_utilization) or not (0.0 < gpu_memory_utilization <= 1.0):
        raise ValueError(
            f"gpu_memory_utilization must be in (0, 1], got {gpu_memory_utilization}"
        )
    if max_model_len is not None and max_model_len < 1:
        raise ValueError(f"max_model_len must be >= 1, got {max_model_len}")

    worker_ext_qualname = (
        f"{VllmAscendDecodeBaselineWorkerExtension.__module__}."
        f"{VllmAscendDecodeBaselineWorkerExtension.__qualname__}"
    )
    kwargs: dict[str, Any] = {
        "model": model_path if model_path is not None else config.model_id,
        "dtype": dtype,
        "tensor_parallel_size": config.tp_world_size,
        "block_size": config.block_size,
        "enforce_eager": True,
        "gpu_memory_utilization": gpu_memory_utilization,
        "trust_remote_code": trust_remote_code,
        "worker_extension_cls": worker_ext_qualname,
    }
    if max_model_len is not None:
        kwargs["max_model_len"] = int(max_model_len)

    if extra_kwargs:
        forbidden = (
            "speculative_config",
            "speculative_model",
            "kv_transfer_config",
            "enable_expert_parallel",
        )
        for key in forbidden:
            if extra_kwargs.get(key):
                raise ValueError(
                    f"ordinary MoE decode baseline forbids vLLM option {key!r}"
                )
        if "tensor_parallel_size" in extra_kwargs:
            if int(extra_kwargs["tensor_parallel_size"]) != config.tp_world_size:
                raise ValueError(
                    "extra_kwargs tensor_parallel_size conflicts with OrdinaryMoEDecodeConfig"
                )
        if "enforce_eager" in extra_kwargs:
            if not bool(extra_kwargs["enforce_eager"]):
                raise ValueError(
                    "extra_kwargs enforce_eager=False conflicts with PR #916 fail-closed "
                    "eager-only MoE rollout contract"
                )
        _validate_extra_compilation_and_additional_config(extra_kwargs)
        kwargs.update(extra_kwargs)
    return kwargs


def write_baseline_report_json(
    report: OrdinaryMoEDecodeBaselineReport,
    output_path: str | os.PathLike[str],
    *,
    repeat_comparison: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically persist a Task 47 baseline report (and optional repeat check) to JSON."""

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = report.to_dict()
    if repeat_comparison is not None:
        payload["repeat_comparison"] = dict(repeat_comparison)
    if metadata is not None:
        payload["metadata"] = dict(metadata)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, target)
    return target


__all__ = [
    "BASELINE_SCHEMA_VERSION",
    "BaselinePerformanceRecord",
    "DecodeStepOutput",
    "DecodeStepRecord",
    "OrdinaryMoEDecodeBaselineReport",
    "OrdinaryMoEDecodeConfig",
    "PagedKVStepState",
    "ProjectionExecutionCounter",
    "VllmAscendDecodeBaselineWorkerExtension",
    "WorkerKVStepTrace",
    "WorkerMemorySnapshot",
    "build_vllm_llm_kwargs",
    "build_vllm_ordinary_decode_step_fn",
    "compare_decode_reports_bitwise",
    "gather_paged_kv_exact",
    "run_ordinary_moe_decode_baseline",
    "run_vllm_ordinary_moe_decode_baseline",
    "validate_ascend_decode_plan_config",
    "validate_paged_kv_step",
    "verify_decode_against_dense_reference",
    "write_baseline_report_json",
]
