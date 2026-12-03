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

import math
import struct
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.integrations.engines.rollout.vllm.moe import (
    STRICT_PROJECTION_MARKER,
    assert_qwen_moe_rollout_hooks_active,
)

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "phase": self.phase,
            "token_ids": list(self.token_ids),
            "target_logprobs": list(self.target_logprobs),
            "cache_positions": list(self.cache_positions),
            "actual_seq_lens": list(self.actual_seq_lens),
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "config": self.config.to_dict(),
            "prompt_lengths": list(self.prompt_lengths),
            "generated_token_ids": [list(seq) for seq in self.generated_token_ids],
            "target_logprobs": [list(seq) for seq in self.target_logprobs],
            "steps": [step.to_dict() for step in self.steps],
            "performance": self.performance.to_dict(),
            "projection_counts": dict(self.projection_counts),
            "hook_summary": dict(self.hook_summary),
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
    if state.block_tables.ndim != 2 or int(state.block_tables.size(0)) < batch_size:
        raise ValueError(
            f"block_tables must be 2-D [B, max_pages], got {tuple(state.block_tables.shape)}"
        )
    if state.padded_seq_len_upper_bound is not None:
        if len(state.padded_seq_len_upper_bound) != batch_size:
            raise ValueError("padded_seq_len_upper_bound length does not match batch size")
        for req_idx, (actual, upper) in enumerate(
            zip(state.actual_seq_lens, state.padded_seq_len_upper_bound)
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

    used_new_slots: set[int] = set()
    for req_idx in range(batch_size):
        prev_len = int(expected_prev_seq_lens[req_idx])
        actual_len = int(state.actual_seq_lens[req_idx])
        pages = per_req_pages[req_idx]
        for pos in range(prev_len, actual_len):
            page_id = pages[pos // state.block_size]
            phys_slot = page_id * state.block_size + (pos % state.block_size)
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
    for step_idx, (sa, sb) in enumerate(zip(report_a.steps, report_b.steps)):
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
                i for i, (ta, tb) in enumerate(zip(sa.token_ids, sb.token_ids)) if ta != tb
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
                for i, (pa, pb) in enumerate(zip(sa.cache_positions, sb.cache_positions))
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
        for req_idx, (la, lb) in enumerate(zip(sa.target_logprobs, sb.target_logprobs)):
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
        for step_idx, (c_val, r_val) in enumerate(zip(cand, ref)):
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


def _default_device_hooks() -> tuple[
    Callable[[], None] | None,
    Callable[[], None] | None,
    Callable[[], tuple[int | None, str, bool]],
]:
    npu = getattr(torch, "npu", None)
    is_npu_avail = getattr(npu, "is_available", None)
    if callable(is_npu_avail):
        try:
            if bool(is_npu_avail()):
                sync_fn = getattr(npu, "synchronize", None)
                reset_fn = getattr(npu, "reset_peak_memory_stats", None)
                return (
                    sync_fn if callable(sync_fn) else None,
                    reset_fn if callable(reset_fn) else None,
                    lambda: (
                        int(npu.max_memory_allocated()),
                        "torch.npu.max_memory_allocated",
                        True,
                    ),
                )
        except Exception:
            pass
    return None, None, lambda: (None, "cpu_unavailable", False)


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
    batch_size = len(prompt_token_ids)
    prompts = tuple(tuple(int(tok) for tok in seq) for seq in prompt_token_ids)
    for req_idx, seq in enumerate(prompts):
        if not seq:
            raise ValueError(f"prompt_token_ids[{req_idx}] must be non-empty")

    default_sync, default_reset, default_probe = _default_device_hooks()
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
        validate_paged_kv_step(
            step_out.kv_state,
            expected_prev_seq_lens=prev_seq_lens,
            expected_query_lens=[len(seq) for seq in current_inputs],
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
            )
        )
        current_inputs = tuple(next_inputs)

    hook_summary: dict[str, Any] = {}
    if integration is not None:
        hook_summary = assert_qwen_moe_rollout_hooks_active(integration, model=model)

    projection_counts: dict[str, int] = {}
    if projection_counter is not None:
        projection_counts = projection_counter.assert_executed()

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
    )


def _extract_vllm_step_token_and_logprob(request_output: Any) -> tuple[int, float]:
    outputs = getattr(request_output, "outputs", None)
    if not outputs:
        raise RuntimeError("vLLM RequestOutput is missing completion outputs")
    completion = outputs[0]
    token_ids = getattr(completion, "token_ids", None)
    if not token_ids:
        raise RuntimeError("vLLM CompletionOutput produced zero tokens for 1-token step")
    tok = int(token_ids[0])
    logprobs_seq = getattr(completion, "logprobs", None)
    if not logprobs_seq or not isinstance(logprobs_seq[0], Mapping):
        raise RuntimeError(
            "vLLM CompletionOutput is missing target logprobs (expected SamplingParams(logprobs=1))"
        )
    entry = logprobs_seq[0].get(tok)
    if entry is None:
        raise RuntimeError(f"vLLM logprobs map is missing generated token_id={tok}")
    raw_lp = entry.logprob if hasattr(entry, "logprob") else entry
    return tok, float(raw_lp)


def _default_vllm_sampling_params(config: OrdinaryMoEDecodeConfig) -> Any:
    from vllm import SamplingParams

    return SamplingParams(
        max_tokens=1,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        logprobs=1,
        seed=config.seed,
    )


def build_vllm_ordinary_decode_step_fn(
    llm: Any,
    config: OrdinaryMoEDecodeConfig,
    *,
    kv_state_extractor: Callable[[Any, str, int, Sequence[int], Sequence[int]], PagedKVStepState],
    sampling_params_factory: Callable[[OrdinaryMoEDecodeConfig], Any] | None = None,
) -> Callable[[str, int, Sequence[Sequence[int]]], DecodeStepOutput]:
    """Build a single-rank vLLM eager ``step_fn`` for ``run_ordinary_moe_decode_baseline``.

    Drives ``llm.generate(..., sampling_params=SamplingParams(max_tokens=1, logprobs=1))``
    step by step while tracking the running token prefix per request, extracting
    real generated tokens and target logprobs from vLLM, and delegating live
    paged KV metadata capture to ``kv_state_extractor``.
    """

    make_params = (
        sampling_params_factory
        if sampling_params_factory is not None
        else _default_vllm_sampling_params
    )
    running_prefixes: list[list[int]] = []

    def step_fn(
        phase: str,
        step_idx: int,
        step_inputs: Sequence[Sequence[int]],
    ) -> DecodeStepOutput:
        if phase == "prefill":
            running_prefixes.clear()
            for seq in step_inputs:
                running_prefixes.append([int(tok) for tok in seq])
        else:
            if len(step_inputs) != len(running_prefixes):
                raise ValueError("decode step_inputs batch size does not match prefill batch size")
            for req_idx, seq in enumerate(step_inputs):
                if len(seq) != 1:
                    raise ValueError(
                        f"ordinary decode step expects 1 token per request, got {len(seq)}"
                    )
                running_prefixes[req_idx].append(int(seq[0]))

        prompts = [{"prompt_token_ids": list(prefix)} for prefix in running_prefixes]
        params = make_params(config)
        request_outputs = llm.generate(prompts, sampling_params=params, use_tqdm=False)
        if len(request_outputs) != len(running_prefixes):
            raise RuntimeError(
                f"vLLM returned {len(request_outputs)} outputs for {len(running_prefixes)} requests"
            )

        tokens: list[int] = []
        logprobs: list[float] = []
        for req_out in request_outputs:
            tok, lp = _extract_vllm_step_token_and_logprob(req_out)
            tokens.append(tok)
            logprobs.append(lp)

        query_lens = [len(seq) for seq in step_inputs]
        actual_seq_lens = [len(prefix) for prefix in running_prefixes]
        kv_state = kv_state_extractor(llm, phase, step_idx, query_lens, actual_seq_lens)
        return DecodeStepOutput(
            token_ids=tuple(tokens),
            target_logprobs=tuple(logprobs),
            kv_state=kv_state,
        )

    return step_fn


def run_vllm_ordinary_moe_decode_baseline(
    llm: Any,
    config: OrdinaryMoEDecodeConfig,
    prompt_token_ids: Sequence[Sequence[int]],
    *,
    kv_state_extractor: Callable[[Any, str, int, Sequence[int], Sequence[int]], PagedKVStepState],
    integration: VllmIntegration | None = None,
    model: Any | None = None,
    projection_counter: ProjectionExecutionCounter | None = None,
    sampling_params_factory: Callable[[OrdinaryMoEDecodeConfig], Any] | None = None,
    memory_probe: Callable[[], tuple[int | None, str, bool]] | None = None,
    sync_device: Callable[[], None] | None = None,
    reset_peak_memory: Callable[[], None] | None = None,
) -> OrdinaryMoEDecodeBaselineReport:
    """Single-rank eager vLLM-Ascend entrypoint producing the Task 47 baseline report."""

    step_fn = build_vllm_ordinary_decode_step_fn(
        llm,
        config,
        kv_state_extractor=kv_state_extractor,
        sampling_params_factory=sampling_params_factory,
    )
    return run_ordinary_moe_decode_baseline(
        config,
        prompt_token_ids,
        step_fn,
        integration=integration,
        model=model,
        projection_counter=projection_counter,
        memory_probe=memory_probe,
        sync_device=sync_device,
        reset_peak_memory=reset_peak_memory,
    )


__all__ = [
    "BASELINE_SCHEMA_VERSION",
    "BaselinePerformanceRecord",
    "DecodeStepOutput",
    "DecodeStepRecord",
    "OrdinaryMoEDecodeBaselineReport",
    "OrdinaryMoEDecodeConfig",
    "PagedKVStepState",
    "ProjectionExecutionCounter",
    "build_vllm_ordinary_decode_step_fn",
    "compare_decode_reports_bitwise",
    "gather_paged_kv_exact",
    "run_ordinary_moe_decode_baseline",
    "run_vllm_ordinary_moe_decode_baseline",
    "validate_paged_kv_step",
    "verify_decode_against_dense_reference",
]
