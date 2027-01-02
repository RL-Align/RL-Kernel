# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native single-step GRPO live sync smoke & three-view drift report (RFC #1408 row 26, I4).

Drives the full ``v0 -> GRPO step -> versioned adapter publish + ACK + cache invalidation
-> fresh v1 rollout`` loop on Hy4.1-flash and emits a three-view FP32 drift report
comparing:
1. ``rollout``: selected-token FP32 log-probs captured by the rollout worker's independent
   sampler ledger (verified against capture ID & FP32 bytes — refusing actor score echo).
2. ``old-policy``: independent ``eval_mode`` / ``forward_only=True`` actor log-probs.
3. ``grad-actor``: grad-enabled ``train_mode`` actor log-probs from the GRPO loss pass.

Supports both PR #1470's vLLM rollout contracts (``prefix_cache``, ``rollout_logprobs``)
and a self-contained GPU :class:`NativeHy41RolloutWorker` backed by an independent
``Hy41FlashModel`` instance loaded strictly from disk (frozen base + published PEFT LoRA).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from rl_engine.integrations.hy41_flash.adapter_publish import (
    AdapterPublishCoordinator,
    PublishBarrierError,
    PublishedAdapterArtifact,
    RankAck,
    compute_adapter_digest,
    make_adapter_cache_salt,
)
from rl_engine.integrations.hy41_flash.mode_audit import (
    Hy41ModeAuditor,
    ModePropagationError,
    RLKernelMode,
    propagate_rl_kernel_mode,
    scoped_rl_kernel_mode,
    verify_cross_component_mode_propagation,
)
from rl_engine.ops.autograd.backward_runtime import reset_backward_runtime
from rl_engine.runtime.policy import rl_kernel_mode_policy

CONTRACT = "hy41-i4-live-sync-smoke-v1"
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_LORA_SAFETENSORS_KEY_RE = re.compile(r"^(?:base_model\.model\.)?(.+)\.lora_([AB])\.weight$")


def _parse_lora_safetensors_pairs(
    tensors: Mapping[str, torch.Tensor], *, rank: int
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Parse ``lora_A``/``lora_B`` tensors with optional ``base_model.model.`` prefix.

    Matches :func:`adapter_publish.compute_safetensors_pair_checksums` and PR #1470
    ``lora_targets._split_key`` so coordinator, native rollout, and vLLM agree on key layout.
    """
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in tensors.items():
        m = _LORA_SAFETENSORS_KEY_RE.fullmatch(key)
        if m is None:
            raise PublishBarrierError(
                f"Rank {rank} adapter safetensors contains non-LoRA key {key!r}."
            )
        target_name, ab = m.group(1), m.group(2)
        bucket = grouped.setdefault(target_name, {})
        if ab in bucket:
            raise PublishBarrierError(
                f"Rank {rank} duplicate LoRA {ab} weight for target {target_name!r} "
                "(both prefixed and unprefixed keys present)."
            )
        bucket[ab] = tensor
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for target_name, bucket in grouped.items():
        if "A" not in bucket or "B" not in bucket:
            raise PublishBarrierError(
                f"Rank {rank} incomplete LoRA A/B pair for target {target_name!r}."
            )
        pairs[target_name] = (bucket["A"], bucket["B"])
    return pairs


class Hy41LiveSmokeError(RuntimeError):
    """Fail-closed violation during live sync smoke or three-view drift verification."""


@dataclass(frozen=True)
class LogicalTokenKey:
    """RFC #1408 §6.1 logical token key joining rollout and actor log-prob views."""

    target_id: str
    logical_pos: int
    policy_version: int
    reasoning_effort: str = "default"


@dataclass(frozen=True)
class RolloutSampleRecord:
    """Selected-token FP32 log-probs captured independently by the rollout worker."""

    request_id: str
    prompt_ids: tuple[int, ...]
    token_ids: tuple[int, ...]
    logprobs_bytes: bytes
    adapter_version: int
    adapter_digest: str
    capture_id: str
    target_id: str = ""
    reasoning_effort: str = "default"

    def resolved_target_id(self) -> str:
        return self.target_id or self.request_id

    def values(self) -> list[float]:
        return [v for (v,) in struct.iter_unpack("<f", self.logprobs_bytes)]

    def logical_keys(self) -> tuple[LogicalTokenKey, ...]:
        tid = self.resolved_target_id()
        return tuple(
            LogicalTokenKey(
                target_id=tid,
                logical_pos=pos,
                policy_version=int(self.adapter_version),
                reasoning_effort=str(self.reasoning_effort),
            )
            for pos in range(len(self.token_ids))
        )


@dataclass(frozen=True)
class WorkerLedgerEntry:
    """Rollout worker sampler-side ledger record used to reject actor score echo."""

    capture_id: str
    token_ids: tuple[int, ...]
    logprobs_bytes: bytes
    adapter_version: int
    adapter_digest: str


@dataclass(frozen=True)
class LogprobDriftStats:
    """Pairwise FP32 log-prob drift summary across active response tokens."""

    pair_name: str
    num_tokens: int
    max_abs_diff: float
    mean_abs_diff: float
    p99_abs_diff: float
    max_rel_diff: float
    exact_bit_matches: int


@dataclass(frozen=True)
class ThreeViewDriftReport:
    """Three-view FP32 drift report (rollout vs old-policy vs grad-actor) for one version."""

    adapter_version: int
    adapter_digest: str
    rollout_capture_ids: tuple[str, ...]
    old_policy_capture_id: str
    grad_actor_capture_id: str
    rollout_vs_old_policy: LogprobDriftStats
    rollout_vs_grad_actor: LogprobDriftStats
    old_policy_vs_grad_actor: LogprobDriftStats

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LiveSmokeReport:
    """End-to-end ``v0 -> GRPO step -> publish v1 -> fresh v1 rollout`` live smoke report."""

    contract: str
    layout: str
    v0_adapter_digest: str
    v1_adapter_digest: str
    v0_ack_ranks: tuple[int, ...]
    v1_ack_ranks: tuple[int, ...]
    v1_invalidated_digests: tuple[str, ...]
    grpo_loss: float
    grpo_grad_norm: float
    lora_max_abs_delta: float
    v0_drift: ThreeViewDriftReport
    v1_drift: ThreeViewDriftReport
    v0_vs_v1_rollout_logprob_shift: float
    mode_audit: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["v0_ack_ranks"] = list(self.v0_ack_ranks)
        payload["v1_ack_ranks"] = list(self.v1_ack_ranks)
        payload["v1_invalidated_digests"] = list(self.v1_invalidated_digests)
        return payload


def pack_fp32_logprobs(values: Sequence[float]) -> bytes:
    """Pack finite FP32 log-probs as little-endian bytes (matches PR #1470 ``fp32_bytes``)."""
    vals = [float(v) for v in values]
    data = struct.pack(f"<{len(vals)}f", *vals)
    unpacked = [v for (v,) in struct.iter_unpack("<f", data)]
    if any(not torch.isfinite(torch.tensor(v)).item() for v in unpacked):
        raise Hy41LiveSmokeError("Rollout log-probs contain non-finite values.")
    return data


def verify_rollout_source(
    record: RolloutSampleRecord,
    ledger: Mapping[str, WorkerLedgerEntry],
) -> None:
    """Refuse records whose capture ID, tokens, adapter, or FP32 bytes fail worker ledger."""
    entry = ledger.get(record.request_id)
    if entry is None:
        raise Hy41LiveSmokeError(
            f"Rollout source check failed for {record.request_id!r}: missing worker ledger entry."
        )
    if record.capture_id != entry.capture_id:
        raise Hy41LiveSmokeError(
            f"Rollout source check failed for {record.request_id!r}: capture_id mismatch "
            "(actor score echo rejected)."
        )
    if (
        record.adapter_version != entry.adapter_version
        or record.adapter_digest != entry.adapter_digest
    ):
        raise Hy41LiveSmokeError(
            f"Rollout source check failed for {record.request_id!r}: adapter metadata mismatch."
        )
    if not record.token_ids or record.token_ids != entry.token_ids:
        raise Hy41LiveSmokeError(
            f"Rollout source check failed for {record.request_id!r}: token_ids mismatch."
        )
    if record.logprobs_bytes != entry.logprobs_bytes:
        raise Hy41LiveSmokeError(
            f"Rollout source check failed for {record.request_id!r}: FP32 log-prob bytes differ "
            "from rollout worker sampler ledger (actor score echo rejected)."
        )


def _validate_binary_mask(mask: torch.Tensor, *, context: str) -> torch.Tensor:
    """Validate mask contains strictly binary finite values (0/1 or bool) and return bool tensor."""
    m_cpu = mask.detach().cpu()
    if m_cpu.dtype == torch.bool:
        return m_cpu
    m_f = m_cpu.float()
    if not bool(torch.isfinite(m_f).all().item()):
        raise Hy41LiveSmokeError(f"Non-finite values in response_mask during {context}.")
    if not bool(((m_f == 0.0) | (m_f == 1.0)).all().item()):
        raise Hy41LiveSmokeError(
            f"response_mask must contain strictly binary 0/1 values during {context}."
        )
    return m_f == 1.0


def compute_pairwise_drift(
    pair_name: str,
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    mask: torch.Tensor,
) -> LogprobDriftStats:
    """Compute FP32 abs/rel/p99/bit-exact drift statistics over active masked tokens."""
    a = lhs.detach().cpu().float().reshape(-1)
    b = rhs.detach().cpu().float().reshape(-1)
    m = _validate_binary_mask(mask, context=f"drift comparison {pair_name!r}").reshape(-1)
    if a.shape != b.shape or a.shape != m.shape:
        raise Hy41LiveSmokeError(
            f"Drift shape mismatch for {pair_name}: "
            f"{tuple(a.shape)}, {tuple(b.shape)}, {tuple(m.shape)}"
        )
    av = a[m]
    bv = b[m]
    n = int(av.numel())
    if n == 0:
        raise Hy41LiveSmokeError(f"Zero active tokens for drift comparison {pair_name!r}.")
    if not bool(torch.isfinite(av).all().item()) or not bool(torch.isfinite(bv).all().item()):
        raise Hy41LiveSmokeError(
            f"Non-finite log-probs detected in drift comparison {pair_name!r} "
            "(NaN/Inf values cannot match)."
        )
    diff = (av - bv).abs()
    denom = bv.abs().clamp(min=1e-6)
    rel = diff / denom
    p99 = float(torch.quantile(diff, 0.99).item()) if n > 1 else float(diff[0].item())
    exact = int((av.view(torch.int32) == bv.view(torch.int32)).sum().item())
    return LogprobDriftStats(
        pair_name=pair_name,
        num_tokens=n,
        max_abs_diff=float(diff.max().item()),
        mean_abs_diff=float(diff.mean().item()),
        p99_abs_diff=p99,
        max_rel_diff=float(rel.max().item()),
        exact_bit_matches=exact,
    )


def build_three_view_drift_report(
    *,
    adapter_version: int,
    adapter_digest: str,
    rollout_records: Sequence[RolloutSampleRecord],
    rollout_ledger: Mapping[str, WorkerLedgerEntry],
    old_policy_log_probs: torch.Tensor,
    grad_actor_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    old_policy_capture_id: str,
    grad_actor_capture_id: str,
    actor_row_keys: Sequence[tuple[str, int, str]] | None = None,
) -> ThreeViewDriftReport:
    """Verify provenance and RFC #1408 §6.1 logical-key alignment of all three views."""
    if not rollout_records:
        raise Hy41LiveSmokeError("rollout_records must be non-empty.")
    if not old_policy_capture_id or not grad_actor_capture_id:
        raise Hy41LiveSmokeError("old_policy_capture_id and grad_actor_capture_id are required.")
    if old_policy_capture_id == grad_actor_capture_id:
        raise Hy41LiveSmokeError(
            "old_policy_capture_id and grad_actor_capture_id must be distinct forward passes."
        )

    old_mat = old_policy_log_probs.detach().cpu().float()
    actor_mat = grad_actor_log_probs.detach().cpu().float()
    mask_mat = response_mask.detach().cpu()
    if old_mat.ndim != 2 or actor_mat.shape != old_mat.shape or mask_mat.shape != old_mat.shape:
        raise Hy41LiveSmokeError(
            f"Three-view tensor shape mismatch: old={tuple(old_mat.shape)}, "
            f"actor={tuple(actor_mat.shape)}, mask={tuple(mask_mat.shape)}."
        )
    bsz, max_r = int(old_mat.shape[0]), int(old_mat.shape[1])
    if len(rollout_records) != bsz:
        raise Hy41LiveSmokeError(
            f"Rollout record count {len(rollout_records)} != actor batch size {bsz}."
        )

    # Index rollout log-probs by RFC #1408 §6.1 logical key:
    # (target_id, logical_pos, policy_version, reasoning_effort).
    rollout_capture_ids: list[str] = []
    seen_request_ids: set[str] = set()
    seen_capture_ids: set[str] = set()
    rollout_by_key: dict[LogicalTokenKey, float] = {}
    rollout_len_by_row_key: dict[tuple[str, int, str], int] = {}
    for rec in rollout_records:
        verify_rollout_source(rec, rollout_ledger)
        if rec.request_id in seen_request_ids:
            raise Hy41LiveSmokeError(f"Duplicate request_id {rec.request_id!r} in rollout_records.")
        seen_request_ids.add(rec.request_id)
        if rec.capture_id in seen_capture_ids:
            raise Hy41LiveSmokeError(
                f"Duplicate rollout capture_id {rec.capture_id!r} in rollout_records."
            )
        seen_capture_ids.add(rec.capture_id)
        if rec.capture_id in (old_policy_capture_id, grad_actor_capture_id):
            raise Hy41LiveSmokeError(
                f"Rollout capture_id {rec.capture_id!r} collides with actor capture id "
                "(actor score echo rejected)."
            )
        if rec.adapter_version != adapter_version or rec.adapter_digest != adapter_digest:
            raise Hy41LiveSmokeError(
                f"Rollout record {rec.request_id!r} adapter (v{rec.adapter_version}, "
                f"{rec.adapter_digest[:12]}) != report target (v{adapter_version}, "
                f"{adapter_digest[:12]})."
            )
        vals = rec.values()
        if len(vals) != len(rec.token_ids):
            raise Hy41LiveSmokeError(
                f"Rollout record {rec.request_id!r} logprob count {len(vals)} != "
                f"token count {len(rec.token_ids)}."
            )
        if len(vals) > max_r:
            raise Hy41LiveSmokeError(
                f"Rollout response length {len(vals)} exceeds actor tensor width {max_r}."
            )
        row_key = (rec.resolved_target_id(), int(rec.adapter_version), str(rec.reasoning_effort))
        if row_key in rollout_len_by_row_key:
            raise Hy41LiveSmokeError(
                f"Duplicate RFC #1408 logical row key {row_key!r} in rollout_records."
            )
        rollout_len_by_row_key[row_key] = len(vals)
        rollout_capture_ids.append(rec.capture_id)
        for key, lp_val in zip(rec.logical_keys(), vals, strict=True):
            if not bool(torch.isfinite(torch.tensor(lp_val, dtype=torch.float32)).item()):
                raise Hy41LiveSmokeError(f"Non-finite rollout log-prob at logical key {key!r}.")
            rollout_by_key[key] = float(lp_val)

    if actor_row_keys is None:
        resolved_actor_keys = [
            (rec.resolved_target_id(), int(rec.adapter_version), str(rec.reasoning_effort))
            for rec in rollout_records
        ]
    else:
        resolved_actor_keys = [(str(tid), int(ver), str(eff)) for tid, ver, eff in actor_row_keys]
        if len(resolved_actor_keys) != bsz:
            raise Hy41LiveSmokeError(
                f"actor_row_keys length {len(resolved_actor_keys)} != actor batch size {bsz}."
            )
    if len(set(resolved_actor_keys)) != len(resolved_actor_keys):
        raise Hy41LiveSmokeError(
            "One-to-one logical-key violation: duplicate entries found in actor_row_keys."
        )

    # Align rollout log-probs onto actor rows strictly via logical keys, enforcing a
    # strict 1-to-1 bijection across all rollout tokens and active masked actor tokens
    # (no missing rollout tokens, no padded active positions, no silently dropped tokens).
    rollout_mat = torch.zeros_like(old_mat)
    mask_bool = _validate_binary_mask(mask_mat, context="build_three_view_drift_report")
    matched_keys: set[LogicalTokenKey] = set()
    for row_idx, row_key in enumerate(resolved_actor_keys):
        tid, pver, reff = row_key
        if pver != int(adapter_version):
            raise Hy41LiveSmokeError(
                f"Actor row {row_idx} policy_version={pver} != report version {adapter_version}."
            )
        if row_key not in rollout_len_by_row_key:
            raise Hy41LiveSmokeError(
                f"Logical-key join failed: actor row {row_idx} key {row_key!r} "
                "has no matching rollout record."
            )
        r_len = rollout_len_by_row_key[row_key]
        if r_len < max_r and bool(mask_bool[row_idx, r_len:].any().item()):
            raise Hy41LiveSmokeError(
                f"Padding-mask violation on row {row_idx} ({tid!r}): response_mask is active "
                f"beyond rollout length {r_len} (actor width {max_r})."
            )
        for pos in range(max_r):
            if bool(mask_bool[row_idx, pos].item()):
                tok_key = LogicalTokenKey(
                    target_id=tid,
                    logical_pos=pos,
                    policy_version=pver,
                    reasoning_effort=reff,
                )
                if tok_key not in rollout_by_key:
                    raise Hy41LiveSmokeError(f"Logical-key join missing rollout token {tok_key!r}.")
                if tok_key in matched_keys:
                    raise Hy41LiveSmokeError(
                        f"One-to-one logical-key violation: duplicate match on {tok_key!r}."
                    )
                matched_keys.add(tok_key)
                rollout_mat[row_idx, pos] = rollout_by_key[tok_key]

    unmatched_rollout = set(rollout_by_key.keys()) - matched_keys
    if unmatched_rollout:
        first_missing = sorted(
            unmatched_rollout,
            key=lambda k: (k.target_id, k.policy_version, k.reasoning_effort, k.logical_pos),
        )[:5]
        raise Hy41LiveSmokeError(
            f"One-to-one logical-key violation: {len(unmatched_rollout)} rollout token(s) "
            f"dropped by actor response_mask (first: {first_missing!r})."
        )

    return ThreeViewDriftReport(
        adapter_version=int(adapter_version),
        adapter_digest=str(adapter_digest),
        rollout_capture_ids=tuple(rollout_capture_ids),
        old_policy_capture_id=str(old_policy_capture_id),
        grad_actor_capture_id=str(grad_actor_capture_id),
        rollout_vs_old_policy=compute_pairwise_drift(
            "rollout_vs_old_policy", rollout_mat, old_mat, mask_mat
        ),
        rollout_vs_grad_actor=compute_pairwise_drift(
            "rollout_vs_grad_actor", rollout_mat, actor_mat, mask_mat
        ),
        old_policy_vs_grad_actor=compute_pairwise_drift(
            "old_policy_vs_grad_actor", old_mat, actor_mat, mask_mat
        ),
    )


class NativeHy41RolloutWorker:
    """Independent native Hy4.1-flash rollout worker with unmerged LoRA, cache, and ledger.

    Holds its own model instance loaded from the frozen checkpoint on disk, loads unmerged
    PEFT LoRA weights solely from published ``adapter_dir`` files, maintains a local prefix
    cache table cleared on every version switch, and captures sampled FP32 log-probs in an
    independent sampler-side ledger.
    """

    def __init__(
        self,
        *,
        rank: int,
        hf_model_path: str | Path,
        dtype: str = "bfloat16",
        device: str | torch.device | None = None,
        mode: str | RLKernelMode = RLKernelMode.OFF,
    ) -> None:
        from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
            compute_base_model_digest,
        )
        from rl_engine.integrations.hy41_flash.mlite_checkpoint import load_hf_weights
        from rl_engine.integrations.hy41_flash.mlite_config import Hy41FlashConfig
        from rl_engine.integrations.hy41_flash.mlite_model import Hy41FlashModel

        self.rank = int(rank)
        self.hf_model_path = str(Path(hf_model_path).resolve())
        self.device = torch.device(
            device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.policy, self.worker_env = propagate_rl_kernel_mode(mode)
        self.cfg = Hy41FlashConfig.from_hf(self.hf_model_path)
        model = Hy41FlashModel(self.cfg)
        target_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32
        model = model.to(dtype=target_dtype)
        # Preserve mandatory FP32 modules/params matching I1 build_model.
        with torch.no_grad():
            model.model.hc_head.to(torch.float32)
            for layer in model.model.layers:
                layer.hc_attn_layer.to(torch.float32)
                layer.hc_mlp_layer.to(torch.float32)
                layer.self_attn.learnable_sink_param.data = (
                    layer.self_attn.learnable_sink_param.data.float()
                )
                if layer.self_attn.compressed_indexer is not None:
                    ci = layer.self_attn.compressed_indexer
                    ci.key_value_projection.to(torch.float32)
                    ci.key_gate_projection.to(torch.float32)
                    ci.key_norm.to(torch.float32)
                    ci.intra_group_ape.data = ci.intra_group_ape.data.float()
                if hasattr(layer.mlp, "gate"):
                    layer.mlp.gate.to(torch.float32)
                if layer.engram_layer is not None:
                    layer.engram_layer.lookup_table.data = layer.engram_layer.lookup_table.data.to(
                        torch.int32
                    )
        model = model.to(self.device)
        load_hf_weights(model, self.hf_model_path, self.cfg)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        self.model = model
        self.base_model_digest = compute_base_model_digest(self.model)
        self._active_artifact: PublishedAdapterArtifact | None = None
        self._prefix_cache: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}
        self._ledger: dict[str, WorkerLedgerEntry] = {}
        self.cache_invalidation_count = 0

    def query_runtime_info(self) -> dict[str, Any]:
        """Collect configured/executed kernel mode, PID, and active digest for this worker."""
        return {
            "rank": self.rank,
            "pid": os.getpid(),
            "rl_kernel_mode": self.worker_env.get("RL_KERNEL_MODE"),
            "installed": self._active_artifact is not None,
            "adapter_digest": (
                self._active_artifact.adapter_digest if self._active_artifact is not None else ""
            ),
            "adapter_version": (
                self._active_artifact.adapter_version if self._active_artifact is not None else -1
            ),
        }

    def apply_adapter_and_invalidate(self, artifact: PublishedAdapterArtifact) -> RankAck:
        """Load unmerged PEFT LoRA from ``artifact.adapter_dir``, verify digest, reset cache.

        Independently binds on this worker rank:
        - ``base_model_digest`` by recomputing live frozen-base SHA-256 on ``self.model``;
        - ``adapter_digest`` and ``cache_salt`` directly from ``artifact.adapter_dir``;
        - ``adapter_version`` against ``adapter_config.json['hy41_adapter_version']``;
        - ``installed_weights_digest`` by reading back live GPU LoRA tensors after copy.
        """
        from safetensors.torch import load_file

        from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
            compute_base_model_digest,
        )

        live_base_digest = compute_base_model_digest(self.model)
        if live_base_digest != self.base_model_digest:
            raise PublishBarrierError(
                f"Rank {self.rank} frozen base weights mutated in place: "
                f"live={live_base_digest[:12]} != boot={self.base_model_digest[:12]}."
            )
        if live_base_digest != artifact.base_model_digest:
            raise PublishBarrierError(
                f"Rank {self.rank} live base_model_digest {live_base_digest[:12]} "
                f"!= published artifact base_model_digest {artifact.base_model_digest[:12]}."
            )

        computed_digest = compute_adapter_digest(artifact.adapter_dir)
        if computed_digest != artifact.adapter_digest:
            raise PublishBarrierError(
                f"Rank {self.rank} digest verification failed on disk: "
                f"{computed_digest[:12]} != {artifact.adapter_digest[:12]}."
            )
        derived_cache_salt = make_adapter_cache_salt(computed_digest)
        if derived_cache_salt != artifact.cache_salt:
            raise PublishBarrierError(
                f"Rank {self.rank} derived cache_salt {derived_cache_salt!r} "
                f"!= artifact cache_salt {artifact.cache_salt!r}."
            )

        peft_cfg = json.loads(
            (Path(artifact.adapter_dir) / "adapter_config.json").read_text(encoding="utf-8")
        )
        if peft_cfg.get("peft_type") != "LORA":
            raise PublishBarrierError(
                f"Rank {self.rank} refused non-LORA adapter "
                f"peft_type={peft_cfg.get('peft_type')!r}."
            )
        if peft_cfg.get("modules_to_save"):
            raise PublishBarrierError(
                f"Rank {self.rank} refused adapter with forbidden modules_to_save."
            )
        if peft_cfg.get("hy41_unmerged") is False:
            raise PublishBarrierError(f"Rank {self.rank} requires unmerged LoRA weights.")
        cfg_version = peft_cfg.get("hy41_adapter_version")
        if cfg_version is not None:
            if isinstance(cfg_version, bool) or not isinstance(cfg_version, int):
                raise PublishBarrierError(
                    f"Rank {self.rank} invalid hy41_adapter_version={cfg_version!r} in config."
                )
            if cfg_version != int(artifact.adapter_version):
                raise PublishBarrierError(
                    f"Rank {self.rank} adapter_config version v{cfg_version} "
                    f"!= published v{artifact.adapter_version}."
                )
        raw_rank = peft_cfg.get("r")
        raw_alpha = peft_cfg.get("lora_alpha")
        if isinstance(raw_rank, bool) or not isinstance(raw_rank, int) or raw_rank <= 0:
            raise PublishBarrierError(f"Rank {self.rank} invalid LoRA rank {raw_rank!r}.")
        if (
            isinstance(raw_alpha, bool)
            or not isinstance(raw_alpha, (int, float))
            or not math.isfinite(float(raw_alpha))
            or float(raw_alpha) <= 0.0
        ):
            raise PublishBarrierError(f"Rank {self.rank} invalid LoRA alpha {raw_alpha!r}.")
        rank = raw_rank
        alpha = float(raw_alpha)
        raw_targets = peft_cfg.get("target_modules")
        if (
            not isinstance(raw_targets, list)
            or not raw_targets
            or not all(isinstance(t, str) and t for t in raw_targets)
            or len(set(raw_targets)) != len(raw_targets)
        ):
            raise PublishBarrierError(f"Rank {self.rank} invalid target_modules in adapter_config.")
        targets = tuple(raw_targets)
        if sorted(targets) != sorted(artifact.targets):
            raise PublishBarrierError(
                f"Rank {self.rank} adapter_config target_modules mismatch "
                "published artifact targets."
            )
        tensors = load_file(str(Path(artifact.adapter_dir) / "adapter_model.safetensors"))
        parsed_pairs = _parse_lora_safetensors_pairs(tensors, rank=self.rank)
        if set(parsed_pairs.keys()) != set(targets):
            raise PublishBarrierError(
                f"Rank {self.rank} adapter safetensors keys do not match expected LoRA targets."
            )
        for name in sorted(targets):
            t_a, t_b = parsed_pairs[name]
            if t_a.ndim != 2 or t_b.ndim != 2 or t_a.shape[0] != rank or t_b.shape[1] != rank:
                raise PublishBarrierError(
                    f"Rank {self.rank} invalid LoRA shapes on {name!r}: "
                    f"rank={rank}, A={tuple(t_a.shape)}, B={tuple(t_b.shape)}."
                )
            if not bool(torch.isfinite(t_a).all().item()) or not bool(
                torch.isfinite(t_b).all().item()
            ):
                raise PublishBarrierError(
                    f"Rank {self.rank} non-finite LoRA weights detected on {name!r}."
                )

        if self.model._attached_lora_targets:
            if tuple(sorted(self.model._attached_lora_targets.keys())) != tuple(sorted(targets)):
                raise PublishBarrierError(
                    f"Rank {self.rank} cannot hot-swap mismatched LoRA target set."
                )
            for name in sorted(targets):
                delta_mod = self.model._attached_lora_targets[name]
                t_a, t_b = parsed_pairs[name]
                if (
                    int(delta_mod.rank) != rank
                    or not math.isclose(float(delta_mod.alpha), alpha, rel_tol=1e-6, abs_tol=1e-8)
                    or tuple(delta_mod.lora_a.shape) != tuple(t_a.shape)
                    or tuple(delta_mod.lora_b.shape) != tuple(t_b.shape)
                ):
                    raise PublishBarrierError(
                        f"Rank {self.rank} cannot hot-swap incompatible LoRA rank/alpha/shape "
                        f"on {name!r}."
                    )
        else:
            self.model.attach_unmerged_lora(targets, rank=rank, alpha=alpha, dtype=torch.float32)
            self.model.freeze_base_and_engram()
            for p in self.model.parameters():
                p.requires_grad_(False)

        # Stage and validate every target tensor on device BEFORE mutating any live GPU weight.
        staged: list[tuple[str, Any, torch.Tensor, torch.Tensor]] = []
        for name in sorted(self.model._attached_lora_targets):
            delta_mod = self.model._attached_lora_targets[name]
            raw_a, raw_b = parsed_pairs[name]
            exp_a = raw_a.to(device=self.device, dtype=delta_mod.lora_a.dtype)
            exp_b = raw_b.to(device=self.device, dtype=delta_mod.lora_b.dtype)
            if tuple(exp_a.shape) != tuple(delta_mod.lora_a.shape) or tuple(exp_b.shape) != tuple(
                delta_mod.lora_b.shape
            ):
                raise PublishBarrierError(
                    f"Rank {self.rank} LoRA shape mismatch on {name!r}: "
                    f"A={tuple(exp_a.shape)} vs {tuple(delta_mod.lora_a.shape)}, "
                    f"B={tuple(exp_b.shape)} vs {tuple(delta_mod.lora_b.shape)}."
                )
            if not bool(torch.isfinite(exp_a).all().item()) or not bool(
                torch.isfinite(exp_b).all().item()
            ):
                raise PublishBarrierError(
                    f"Rank {self.rank} non-finite staged LoRA weights on {name!r}."
                )
            staged.append((name, delta_mod, exp_a, exp_b))

        h_live = hashlib.sha256()
        with torch.no_grad():
            for name, delta_mod, exp_a, exp_b in staged:
                delta_mod.lora_a.copy_(exp_a)
                delta_mod.lora_b.copy_(exp_b)
                # Read back live installed GPU weights to bind ACK directly to VRAM tensors.
                live_a = delta_mod.lora_a.detach()
                live_b = delta_mod.lora_b.detach()
                if not torch.equal(live_a, exp_a) or not torch.equal(live_b, exp_b):
                    raise PublishBarrierError(
                        f"Rank {self.rank} live installed LoRA weights diverged on {name!r}."
                    )
                for tag, live_t in ((b"A:", live_a), (b"B:", live_b)):
                    cpu_t = live_t.contiguous().cpu()
                    h_live.update(name.encode("utf-8"))
                    h_live.update(tag)
                    h_live.update(str(tuple(cpu_t.shape)).encode("ascii"))
                    h_live.update(str(cpu_t.dtype).encode("ascii"))
                    h_live.update(cpu_t.reshape(-1).view(torch.uint8).numpy().tobytes())

        installed_weights_digest = h_live.hexdigest()
        # Invalidate local prefix-cache entries cleanly on every publish.
        self._prefix_cache.clear()
        self.cache_invalidation_count += 1
        self._active_artifact = artifact

        return RankAck(
            rank=self.rank,
            adapter_version=artifact.adapter_version,
            adapter_digest=computed_digest,
            base_model_digest=live_base_digest,
            cache_invalidated=True,
            cache_salt=derived_cache_salt,
            unmerged=True,
            executed_mode=str(self.worker_env.get("RL_KERNEL_MODE", "")),
            installed_weights_digest=installed_weights_digest,
            worker_base_weights_digest=live_base_digest,
        )

    def sample_batch(
        self,
        prompts: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        coordinator: AdapterPublishCoordinator,
        expected_version: int,
        temperature: float = 1.0,
        forced_response_ids: Sequence[Sequence[int]] | None = None,
        auditor: Hy41ModeAuditor | None = None,
    ) -> tuple[list[list[int]], list[RolloutSampleRecord], dict[str, WorkerLedgerEntry]]:
        """Generate or score responses after passing the publish ACK & prefix-cache barrier."""
        if self._active_artifact is None:
            raise PublishBarrierError(f"Rank {self.rank} has no active adapter loaded.")
        receipt = coordinator.assert_ready_for_sampling(
            expected_version=expected_version,
            cache_salt=self._active_artifact.cache_salt,
        )
        art = receipt.artifact
        if art.adapter_digest != self._active_artifact.adapter_digest:
            raise PublishBarrierError(
                f"Rank {self.rank} active digest {self._active_artifact.adapter_digest[:12]} "
                f"!= committed {art.adapter_digest[:12]}."
            )

        if auditor is not None:
            strict_requested = auditor.policy.provider_mode == "strict"
            auditor.record_dispatch(
                "rollout",
                "hy41_flash_decode",
                requested_backend="rl_kernel_strict" if strict_requested else "native_eager",
                executed_backend="native_eager",
                is_fallback=strict_requested,
                fallback_reason=(
                    "Native I4 rollout does not bind Strict RL-Kernel operators"
                    if strict_requested
                    else ""
                ),
                used_rl_kernel=False,
            )

        responses: list[list[int]] = []
        records: list[RolloutSampleRecord] = []
        ledger_out: dict[str, WorkerLedgerEntry] = {}

        self.model.eval()
        with scoped_rl_kernel_mode(self.policy.mode), torch.no_grad():
            for idx, prompt in enumerate(prompts):
                req_id = f"hy41-r{self.rank}-v{art.adapter_version}-q{idx}-{uuid.uuid4().hex[:8]}"
                capture_id = f"rollout-r{self.rank}-v{art.adapter_version}-{uuid.uuid4().hex[:12]}"
                prompt_tuple = tuple(int(t) for t in prompt)
                seq = list(prompt_tuple)
                sampled_toks: list[int] = []
                sampled_lps: list[float] = []

                if forced_response_ids is not None:
                    resp = [int(t) for t in forced_response_ids[idx]]
                    full = torch.tensor([seq + resp], dtype=torch.int64, device=self.device)
                    logits_fp32 = self.model(full)["logits"][0].float() / float(temperature)
                    logp_all = F.log_softmax(logits_fp32, dim=-1)
                    p_len = len(prompt_tuple)
                    for step_i, tok in enumerate(resp):
                        lp = float(logp_all[p_len - 1 + step_i, tok].item())
                        sampled_toks.append(tok)
                        sampled_lps.append(lp)
                    self._prefix_cache[(art.cache_salt, prompt_tuple)] = (
                        logits_fp32[p_len - 1].detach().cpu()
                    )
                else:
                    for step_i in range(int(max_new_tokens)):
                        cur = torch.tensor([seq], dtype=torch.int64, device=self.device)
                        logits_fp32 = self.model(cur)["logits"][0, -1].float() / float(temperature)
                        if step_i == 0:
                            self._prefix_cache[(art.cache_salt, prompt_tuple)] = (
                                logits_fp32.detach().cpu()
                            )
                        logp = F.log_softmax(logits_fp32, dim=-1)
                        # Deterministic greedy decode per prompt for reproducible smoke runs.
                        tok = int(torch.argmax(logp).item())
                        if tok == 0:
                            tok = 1
                        lp = float(logp[tok].item())
                        seq.append(tok)
                        sampled_toks.append(tok)
                        sampled_lps.append(lp)

                lp_bytes = pack_fp32_logprobs(sampled_lps)
                entry = WorkerLedgerEntry(
                    capture_id=capture_id,
                    token_ids=tuple(sampled_toks),
                    logprobs_bytes=lp_bytes,
                    adapter_version=art.adapter_version,
                    adapter_digest=art.adapter_digest,
                )
                self._ledger[req_id] = entry
                ledger_out[req_id] = entry
                responses.append(sampled_toks)
                records.append(
                    RolloutSampleRecord(
                        request_id=req_id,
                        prompt_ids=prompt_tuple,
                        token_ids=tuple(sampled_toks),
                        logprobs_bytes=lp_bytes,
                        adapter_version=art.adapter_version,
                        adapter_digest=art.adapter_digest,
                        capture_id=capture_id,
                    )
                )
        return responses, records, ledger_out


def run_hy41_live_sync_smoke(
    *,
    hf_model_path: str | Path,
    work_dir: str | Path,
    lora_targets: Sequence[str],
    prompts: Sequence[Sequence[int]],
    rewards: Sequence[float],
    n_routed_experts: int,
    layout: str = "F4",
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    lr: float = 2e-2,
    max_new_tokens: int = 5,
    num_rollout_ranks: int = 2,
    dtype: str = "bfloat16",
    mode: str | RLKernelMode = RLKernelMode.OFF,
) -> LiveSmokeReport:
    """Execute full ``v0 -> GRPO step -> publish v1 + ACK -> fresh v1 rollout`` live smoke."""
    from verl.workers.utils.padding import no_padding_2_padding

    from rl_engine.integrations.hy41_flash.grpo_step_runner import (
        GrpoLossConfig,
        build_verl_grpo_batch,
        run_hy41_grpo_step,
    )
    from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
        compute_base_model_digest,
        export_unmerged_lora_adapter,
    )
    from rl_engine.integrations.hy41_flash.verl_mlite_actor import (
        Hy41VerlMliteActorConfig,
        build_verl_mlite_actor_engine,
    )

    work_root = Path(work_dir)
    work_root.mkdir(parents=True, exist_ok=True)
    auditor = Hy41ModeAuditor(mode)
    strict_requested = auditor.policy.provider_mode == "strict"

    with scoped_rl_kernel_mode(auditor.mode):
        # 1. Build real verl + MegatronLiteEngine actor (row 24 + row 23).
        actor_cfg = Hy41VerlMliteActorConfig(
            hf_model_path=str(hf_model_path),
            lora_targets=tuple(lora_targets),
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lr=lr,
            weight_decay=0.0,
            clip_grad=1.0,
            total_training_steps=4,
            dtype=dtype,
            n_routed_experts=n_routed_experts,
        )
        actor_engine = build_verl_mlite_actor_engine(actor_cfg, initialize=True)
        base_digest = compute_base_model_digest(actor_engine.module)
        cfg_fp = actor_engine.handle._extras["model_cfg"].config_fingerprint()

        # 2. Build independent multi-rank rollout workers and verify real RL_KERNEL_MODE env.
        workers = [
            NativeHy41RolloutWorker(
                rank=r,
                hf_model_path=hf_model_path,
                dtype=dtype,
                mode=auditor.mode,
            )
            for r in range(int(num_rollout_ranks))
        ]
        worker_infos = [w.query_runtime_info() for w in workers]
        for w, info in zip(workers, worker_infos, strict=True):
            verify_cross_component_mode_propagation(
                os.environ,
                {"RL_KERNEL_MODE": str(info["rl_kernel_mode"] or "")},
            )
            if w.base_model_digest != base_digest:
                raise Hy41LiveSmokeError(
                    f"Rollout rank {w.rank} base digest {w.base_model_digest[:12]} "
                    f"!= actor base digest {base_digest[:12]}."
                )

        coordinator = AdapterPublishCoordinator(
            expected_ranks=[w.rank for w in workers],
            base_model_digest=base_digest,
        )

        # 3. Export and publish v0 adapter -> wait for per-rank SHA-256 ACK barrier.
        v0_dir = work_root / "adapter_v0"
        v0_manifest = export_unmerged_lora_adapter(
            actor_engine.module,
            v0_dir,
            adapter_version=0,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            base_model_digest=base_digest,
            config_fingerprint=cfg_fp,
            global_step=0,
            n_routed_experts=n_routed_experts,
            model_config=actor_engine.handle._extras.get("model_cfg"),
        )
        v0_receipt = coordinator.publish_and_apply_to_workers(
            workers, v0_dir, adapter_version=0, step=0
        )

        # 4. Run v0 rollout on worker 0 (post-ACK barrier) and capture independent FP32 log-probs.
        v0_responses, v0_records, v0_ledger = workers[0].sample_batch(
            prompts,
            max_new_tokens=max_new_tokens,
            coordinator=coordinator,
            expected_version=0,
            temperature=1.0,
            auditor=auditor,
        )

        # 5. Run real verl + MegatronLiteEngine GRPO step on v0 rollouts -> export v1 adapter.
        auditor.record_dispatch(
            "actor",
            "hy41_verl_mlite_grpo_step",
            requested_backend="rl_kernel_strict" if strict_requested else "native_eager",
            executed_backend="native_eager",
            is_fallback=strict_requested,
            fallback_reason=(
                "Native I4 actor does not bind Strict RL-Kernel operators"
                if strict_requested
                else ""
            ),
            used_rl_kernel=False,
        )
        batch_v0 = build_verl_grpo_batch(prompts, v0_responses, rewards, temperature=1.0)
        v1_dir = work_root / "adapter_v1"
        reset_backward_runtime()
        step_res = run_hy41_grpo_step(
            actor_engine,
            batch_v0,
            step=1,
            adapter_export_dir=v1_dir,
            adapter_version=1,
            base_model_digest=base_digest,
            config_fingerprint=cfg_fp,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            n_routed_experts=n_routed_experts,
            loss_cfg=GrpoLossConfig(clip_ratio=0.2),
            expected_lora_targets=lora_targets,
        )
        auditor.observe_backward_runtime()
        assert step_res.adapter_manifest is not None

        v0_row_keys = [
            (r.resolved_target_id(), r.adapter_version, r.reasoning_effort) for r in v0_records
        ]
        v0_drift = build_three_view_drift_report(
            adapter_version=0,
            adapter_digest=v0_manifest.adapter_digest,
            rollout_records=v0_records,
            rollout_ledger=v0_ledger,
            old_policy_log_probs=step_res.old_log_probs,
            grad_actor_log_probs=step_res.actor_log_probs,
            response_mask=step_res.response_mask,
            old_policy_capture_id=step_res.old_policy_capture_id,
            grad_actor_capture_id=step_res.grad_actor_capture_id,
            actor_row_keys=v0_row_keys,
        )

        # 6. Publish v1 adapter-only update (v0 -> v1) -> per-rank digest + cache reset + ACK.
        v1_receipt = coordinator.publish_and_apply_to_workers(
            workers, v1_dir, adapter_version=1, step=1
        )

        # 7. Fresh v1 rollout on the same prompts (plus rescoring v0 trajectories under v1).
        v1_responses, v1_records, v1_ledger = workers[0].sample_batch(
            prompts,
            max_new_tokens=max_new_tokens,
            coordinator=coordinator,
            expected_version=1,
            temperature=1.0,
            auditor=auditor,
        )
        _, v1_on_v0_records, _ = workers[0].sample_batch(
            prompts,
            max_new_tokens=max_new_tokens,
            coordinator=coordinator,
            expected_version=1,
            temperature=1.0,
            forced_response_ids=v0_responses,
        )
        v0_lp_vec = torch.tensor([v for r in v0_records for v in r.values()], dtype=torch.float32)
        v1_on_v0_vec = torch.tensor(
            [v for r in v1_on_v0_records for v in r.values()], dtype=torch.float32
        )
        v0_vs_v1_shift = float((v1_on_v0_vec - v0_lp_vec).abs().max().item())
        if not math.isfinite(v0_vs_v1_shift) or v0_vs_v1_shift <= 0.0:
            raise Hy41LiveSmokeError(
                f"v1 rollout produced invalid log-prob shift ({v0_vs_v1_shift}) relative to v0."
            )

        # 8. Recompute actor old-policy & grad-actor views on v1 rollouts for v1 drift report.
        batch_v1 = build_verl_grpo_batch(prompts, v1_responses, rewards, temperature=1.0)
        with actor_engine.eval_mode():
            v1_old_out = actor_engine.forward_backward_batch(
                batch_v1, loss_function=None, forward_only=True
            )
        v1_old_lp = (
            no_padding_2_padding(v1_old_out["model_output"]["log_probs"], batch_v1).detach().float()
        )

        v1_grad_captured: list[torch.Tensor] = []

        def _capture_grad_actor(
            model_output: dict[str, torch.Tensor], data: Any, dp_group: Any = None
        ):
            del dp_group
            lp = no_padding_2_padding(model_output["log_probs"], data)
            v1_grad_captured.append(lp.detach().float().clone())
            return (lp * 0.0).sum(), {}

        with actor_engine.train_mode():
            actor_engine.optimizer_zero_grad()
            actor_engine.forward_backward_batch(
                batch_v1, loss_function=_capture_grad_actor, forward_only=False
            )
            actor_engine.optimizer_zero_grad()

        v1_row_keys = [
            (r.resolved_target_id(), r.adapter_version, r.reasoning_effort) for r in v1_records
        ]
        v1_drift = build_three_view_drift_report(
            adapter_version=1,
            adapter_digest=step_res.adapter_manifest.adapter_digest,
            rollout_records=v1_records,
            rollout_ledger=v1_ledger,
            old_policy_log_probs=v1_old_lp,
            grad_actor_log_probs=v1_grad_captured[0],
            response_mask=batch_v1["padded_response_mask"],
            old_policy_capture_id=f"old_policy:v1:{uuid.uuid4().hex[:10]}",
            grad_actor_capture_id=f"grad_actor:v1:{uuid.uuid4().hex[:10]}",
            actor_row_keys=v1_row_keys,
        )

        mode_summary = auditor.summary()
        mode_summary["worker_runtime_info"] = [w.query_runtime_info() for w in workers]

        return LiveSmokeReport(
            contract=CONTRACT,
            layout=layout,
            v0_adapter_digest=v0_manifest.adapter_digest,
            v1_adapter_digest=step_res.adapter_manifest.adapter_digest,
            v0_ack_ranks=tuple(a.rank for a in v0_receipt.acks),
            v1_ack_ranks=tuple(a.rank for a in v1_receipt.acks),
            v1_invalidated_digests=v1_receipt.invalidated_digests,
            grpo_loss=step_res.loss,
            grpo_grad_norm=step_res.grad_norm,
            lora_max_abs_delta=step_res.lora_max_abs_delta,
            v0_drift=v0_drift,
            v1_drift=v1_drift,
            v0_vs_v1_rollout_logprob_shift=v0_vs_v1_shift,
            mode_audit=mode_summary,
        )


def _ensure_vllm_plugin_path(plugin_root: Path) -> tuple[str, str]:
    """Create a lightweight dist-info so vLLM loads ``register_vllm_plugin`` from checkout."""
    repo_root = Path(__file__).resolve().parents[3]
    dist_info = plugin_root / "rl_kernel_checkout-0.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: rl-kernel-checkout\nVersion: 0\n",
        encoding="utf-8",
    )
    target = "rl_engine.integrations.engines.rollout.vllm.runtime:register_vllm_plugin"
    (dist_info / "entry_points.txt").write_text(
        f"[vllm.general_plugins]\nrl_kernel = {target}\n",
        encoding="utf-8",
    )
    return str(repo_root), str(plugin_root)


try:
    from rl_engine.integrations.hy41_flash.vllm_worker import (
        Hy41FlashWorkerExtension as _BaseHy41WorkerExt,
    )
except ImportError:
    _BaseHy41WorkerExt = object  # type: ignore[misc,assignment]


def _verify_vllm_worker_installed_adapter(
    lora_mgr: Any,
    lora_int_id: int,
    adapter_dir: str,
) -> tuple[bool, bool, bool, str, str, int, str]:
    """Read back live GPU LoRA slot buffers on a vLLM worker and verify against ``adapter_dir``.

    Returns ``(installed, weights_verified, unmerged, adapter_digest, installed_weights_digest,
    checked_slices, error_reason)``. Never mutates manager state or GPU slot buffers.
    """
    if lora_mgr is None:
        return False, False, False, "", "", 0, "worker has no lora_manager"
    list_fn = getattr(lora_mgr, "list_adapters", None)
    installed_ids = [int(x) for x in list_fn()] if callable(list_fn) else []
    if int(lora_int_id) not in installed_ids:
        return False, False, False, "", "", 0, f"lora_int_id={lora_int_id} not registered"

    manager = getattr(lora_mgr, "_adapter_manager", None)
    if manager is None:
        return False, False, False, "", "", 0, "worker lora_manager missing _adapter_manager"
    registered = getattr(manager, "_registered_adapters", {})
    installed_lora = registered.get(int(lora_int_id))
    if installed_lora is None:
        return False, False, False, "", "", 0, f"lora_int_id={lora_int_id} missing adapter entry"
    if getattr(installed_lora, "modules_to_save", None):
        return False, False, False, "", "", 0, "installed adapter carries forbidden modules_to_save"
    index_to_id = list(getattr(manager, "lora_index_to_id", ()))
    if int(lora_int_id) not in index_to_id:
        return False, False, False, "", "", 0, f"lora_int_id={lora_int_id} not active in GPU slot"
    slot = index_to_id.index(int(lora_int_id))

    try:
        from vllm.lora.layers import FusedMoEWithLoRA
        from vllm.lora.request import LoRARequest

        from rl_engine.integrations.hy41_flash.vllm_lora import _holds, _on_other_stage, _slots

        verify_req = LoRARequest(
            lora_name=f"rlk_verify_{int(lora_int_id)}",
            lora_int_id=int(lora_int_id),
            lora_path=str(adapter_dir),
        )
        targets = lora_mgr._rlk_targets(verify_req)
        # _load_adapter allocates a fresh CPU LoRAModel without registering it or touching GPU
        # slots, and _create_merged_loras_inplace mutates ONLY that local CPU LoRAModel object.
        expected_lora = lora_mgr._load_adapter(verify_req)
        manager._validate_moe_lora_format(expected_lora)
        manager._create_merged_loras_inplace(expected_lora)
    except Exception as exc:
        return False, False, False, "", "", 0, f"failed loading expected adapter weights: {exc}"

    if getattr(expected_lora, "modules_to_save", None):
        return False, False, False, "", "", 0, "expected adapter carries forbidden modules_to_save"
    installed_keys = set(getattr(installed_lora, "loras", {}).keys())
    expected_keys = set(getattr(expected_lora, "loras", {}).keys())
    if installed_keys != expected_keys:
        return (
            False,
            False,
            True,
            "",
            "",
            0,
            f"installed LoRA module key set mismatch: "
            f"extra={sorted(installed_keys - expected_keys)[:3]}, "
            f"missing={sorted(expected_keys - installed_keys)[:3]}",
        )

    def _wrapper_slice_buffers(wrapper: Any) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        if isinstance(wrapper, FusedMoEWithLoRA):
            # Slice ordering matches PR #1470 vllm_lora._slots (gate=0 -> w13[0],
            # down=1 -> w2, up=2 -> w13[1]) and lora_targets.EXPERT_PROJECTIONS.
            w13_a, w13_b = wrapper.w13_lora_a_stacked, wrapper.w13_lora_b_stacked
            return {
                0: (w13_a[0][slot], w13_b[0][slot]),
                1: (wrapper.w2_lora_a_stacked[0][slot], wrapper.w2_lora_b_stacked[0][slot]),
                2: (w13_a[1][slot], w13_b[1][slot]),
            }
        a_stack = getattr(wrapper, "lora_a_stacked", None)
        b_stack = getattr(wrapper, "lora_b_stacked", None)
        if a_stack is None or b_stack is None:
            return {}
        return {
            i: (a_buf[slot, 0], b_buf[slot, 0])
            for i, (a_buf, b_buf) in enumerate(zip(a_stack, b_stack, strict=True))
            if a_buf is not None and b_buf is not None
        }

    root = str(getattr(lora_mgr, "_rlk_root", ""))
    wanted: dict[str, set[int]] = {}
    for target in targets:
        wanted.setdefault(target.module, set()).add(target.slice_index or 0)
    wanted_by_full_name = {root + m: s for m, s in wanted.items()}

    h_live = hashlib.sha256()
    checked_slices = 0
    for module in sorted(wanted):
        slices = wanted[module]
        name = root + module
        wrapper = manager.modules.get(name)
        if wrapper is None:
            if _on_other_stage(manager.model, name):
                continue
            return False, False, True, "", "", checked_slices, f"missing wrapped module {module}"
        exp_weights = expected_lora.get_lora(name)
        if exp_weights is None:
            return False, False, True, "", "", checked_slices, f"missing expected weights {module}"
        seen_counts: dict[int, int] = {}
        held: dict[int, bool] = {i: True for i in slices}
        for i, source, buffer in _slots(wrapper, exp_weights, slot):
            ab_idx = seen_counts.get(i, 0)
            seen_counts[i] = ab_idx + 1
            if ab_idx >= 2:
                return (
                    False,
                    False,
                    True,
                    "",
                    "",
                    checked_slices,
                    f"unexpected >2 A/B tensors on {module} slice {i}",
                )
            ok = _holds(buffer, source)
            held[i] = held.get(i, True) and ok
            if not ok:
                return (
                    False,
                    False,
                    True,
                    "",
                    "",
                    checked_slices,
                    f"live GPU slot weights diverge from {adapter_dir} on {module} slice {i}",
                )
            if i in slices:
                ab_tag = "A" if ab_idx == 0 else "B"
                live_slice = (
                    buffer[tuple(slice(n) for n in source.shape)].detach().contiguous().cpu()
                )
                h_live.update(f"{name}:{i}:{ab_tag}:".encode("utf-8"))
                h_live.update(str(tuple(live_slice.shape)).encode("ascii"))
                h_live.update(str(live_slice.dtype).encode("ascii"))
                h_live.update(live_slice.reshape(-1).view(torch.uint8).numpy().tobytes())
        for i in sorted(slices):
            if seen_counts.get(i, 0) != 2 or not held.get(i, False):
                return (
                    False,
                    False,
                    True,
                    "",
                    "",
                    checked_slices,
                    f"missing live GPU slot A/B pair for slice {i} on {module}",
                )
            checked_slices += 1
        # Verify unadapted slices of this packed wrapper are all zeros at `slot`.
        for s_idx, (a_buf, b_buf) in sorted(_wrapper_slice_buffers(wrapper).items()):
            if s_idx in slices:
                continue
            if (
                int(torch.count_nonzero(a_buf).item()) != 0
                or int(torch.count_nonzero(b_buf).item()) != 0
            ):
                return (
                    False,
                    False,
                    True,
                    "",
                    "",
                    checked_slices,
                    f"unadapted slice {s_idx} on {module} contains non-zero GPU slot weights",
                )

    # Verify EVERY unadapted wrapped module in manager.modules has all-zero GPU buffers at `slot`.
    for mod_name, wrapper in sorted(manager.modules.items()):
        if mod_name in wanted_by_full_name:
            continue
        for s_idx, (a_buf, b_buf) in sorted(_wrapper_slice_buffers(wrapper).items()):
            if (
                int(torch.count_nonzero(a_buf).item()) != 0
                or int(torch.count_nonzero(b_buf).item()) != 0
            ):
                return (
                    False,
                    False,
                    True,
                    "",
                    "",
                    checked_slices,
                    f"unadapted module {mod_name} slice {s_idx} contains non-zero GPU slot weights",
                )

    if checked_slices == 0:
        return False, False, True, "", "", 0, "zero verified LoRA GPU slot slices"
    return (
        True,
        True,
        True,
        compute_adapter_digest(adapter_dir),
        h_live.hexdigest(),
        checked_slices,
        "",
    )


def _compute_worker_live_base_digest(model: Any) -> str:
    """Hash every live non-LoRA frozen base parameter on a vLLM worker rank's GPU."""
    if model is None or not callable(getattr(model, "named_parameters", None)):
        return ""
    h = hashlib.sha256()
    count = 0
    for name, param in sorted(model.named_parameters()):
        lower = name.lower()
        if "lora_a" in lower or "lora_b" in lower or ".lora_" in lower:
            continue
        t_cpu = param.detach().contiguous().cpu()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t_cpu.shape)).encode("ascii"))
        h.update(str(t_cpu.dtype).encode("ascii"))
        h.update(t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
        count += 1
    return h.hexdigest() if count > 0 else ""


def _read_adapter_disk_metadata(adapter_dir: str) -> tuple[int | None, str, str]:
    """Read independent version and base_model_digest from ``adapter_dir`` config/manifest."""
    root = Path(adapter_dir)
    disk_version: int | None = None
    manifest_base_digest = ""
    cfg_path = root / "adapter_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return None, "", f"failed reading adapter_config.json: {exc}"
        raw_v = cfg.get("hy41_adapter_version")
        if raw_v is not None:
            if isinstance(raw_v, bool) or not isinstance(raw_v, int):
                return None, "", f"invalid hy41_adapter_version={raw_v!r} in adapter_config.json"
            disk_version = raw_v
    manifest_path = root / "adapter_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return None, "", f"failed reading adapter_manifest.json: {exc}"
        raw_mv = (
            manifest.get("adapter_version")
            if "adapter_version" in manifest
            else manifest.get("version")
        )
        if raw_mv is not None:
            if isinstance(raw_mv, bool) or not isinstance(raw_mv, int):
                return None, "", f"invalid manifest version={raw_mv!r}"
            if disk_version is not None and disk_version != raw_mv:
                return (
                    None,
                    "",
                    f"adapter_config version v{disk_version} != manifest version v{raw_mv}",
                )
            disk_version = raw_mv
        manifest_base_digest = str(
            manifest.get("base_model_digest") or manifest.get("frozen_base_digest") or ""
        )
    return disk_version, manifest_base_digest, ""


class Hy41I4WorkerExtension(_BaseHy41WorkerExt):  # type: ignore[valid-type,misc]
    """vLLM worker extension exposing per-rank runtime mode and weight-bound ACK RPCs.

    Extends PR #1470's ``Hy41FlashWorkerExtension`` so every spawned vLLM worker
    independently binds:
    - process ``RL_KERNEL_MODE``,
    - live GPU LoRA slot weights (``installed_weights_digest``) verified bit-for-bit against
      ``adapter_dir``,
    - live non-LoRA frozen base weights (``worker_base_weights_digest``) verified invariant
      against that rank's boot-time snapshot,
    - ``adapter_version`` derived from ``lora_int_id - 1`` and verified against on-disk
      ``adapter_config.json`` / ``adapter_manifest.json`` (never blindly echoed), and
    - ``cache_salt`` derived independently from the worker's verified ``adapter_digest``.
    """

    def _ensure_boot_base_digest(self) -> str:
        cached = getattr(self, "_rlk_boot_base_weights_digest", None)
        if isinstance(cached, str) and cached:
            return cached
        runner = getattr(self, "model_runner", None)
        model = getattr(runner, "model", None) if runner is not None else None
        digest = _compute_worker_live_base_digest(model)
        self._rlk_boot_base_weights_digest = digest
        return digest

    def rlk_worker_runtime_info(self) -> dict[str, Any]:
        """Return actual worker rank, PID, ``RL_KERNEL_MODE``, base digest, and LoRA IDs."""
        rank = int(getattr(self, "rank", 0))
        runner = getattr(self, "model_runner", None)
        lora_mgr = getattr(runner, "lora_manager", None) if runner is not None else None
        list_fn = getattr(lora_mgr, "list_adapters", None) if lora_mgr is not None else None
        installed_ids = sorted(int(x) for x in list_fn()) if callable(list_fn) else []
        boot_base_digest = self._ensure_boot_base_digest()
        return {
            "rank": rank,
            "pid": os.getpid(),
            "rl_kernel_mode": os.environ.get("RL_KERNEL_MODE"),
            "vime_rl_kernel_strict": os.environ.get("VIME_RL_KERNEL_STRICT"),
            "installed_lora_ids": installed_ids,
            "worker_base_weights_digest": boot_base_digest,
        }

    def rlk_verify_installed_adapter(
        self,
        lora_int_id: int,
        adapter_dir: str,
        adapter_version: int,
        cache_salt: str,
    ) -> dict[str, Any]:
        """Verify live GPU LoRA & frozen base buffers and independently bind version/salt."""
        rank = int(getattr(self, "rank", 0))
        runner = getattr(self, "model_runner", None)
        lora_mgr = getattr(runner, "lora_manager", None) if runner is not None else None
        model = getattr(runner, "model", None) if runner is not None else None
        boot_base_digest = self._ensure_boot_base_digest()
        live_base_digest = _compute_worker_live_base_digest(model)
        base_weights_intact = bool(boot_base_digest) and (live_base_digest == boot_base_digest)

        (
            installed,
            weights_verified,
            unmerged,
            digest,
            live_weights_digest,
            checked_slices,
            error_reason,
        ) = _verify_vllm_worker_installed_adapter(lora_mgr, int(lora_int_id), str(adapter_dir))

        derived_version = int(lora_int_id) - 1
        derived_cache_salt = make_adapter_cache_salt(digest) if digest else ""
        disk_version, manifest_base_digest, meta_err = _read_adapter_disk_metadata(str(adapter_dir))

        if not base_weights_intact:
            installed = False
            weights_verified = False
            error_reason = (
                f"frozen base weights drifted on rank {rank}: "
                f"live={live_base_digest[:12]!r} != boot={boot_base_digest[:12]!r}"
            )
        elif meta_err:
            installed = False
            weights_verified = False
            error_reason = meta_err
        elif installed and weights_verified:
            if derived_version != int(adapter_version):
                installed = False
                weights_verified = False
                error_reason = (
                    f"derived slot version v{derived_version} (from lora_int_id={lora_int_id}) "
                    f"!= requested v{adapter_version}"
                )
            elif disk_version is not None and disk_version != derived_version:
                installed = False
                weights_verified = False
                error_reason = (
                    f"on-disk adapter version v{disk_version} != slot version v{derived_version}"
                )
            elif derived_cache_salt != str(cache_salt):
                installed = False
                weights_verified = False
                error_reason = (
                    f"worker-derived cache_salt {derived_cache_salt!r} != expected {cache_salt!r}"
                )

        return {
            "rank": rank,
            "pid": os.getpid(),
            "installed": bool(installed),
            "weights_verified": bool(weights_verified),
            "base_weights_intact": bool(base_weights_intact),
            "worker_base_weights_digest": live_base_digest,
            "manifest_base_model_digest": manifest_base_digest,
            "checked_slices": int(checked_slices),
            "installed_weights_digest": live_weights_digest,
            "error": error_reason,
            "lora_int_id": int(lora_int_id),
            "adapter_version": derived_version,
            "adapter_digest": digest,
            "cache_salt": derived_cache_salt,
            "rl_kernel_mode": os.environ.get("RL_KERNEL_MODE"),
            "unmerged": bool(unmerged),
        }


HY41_I4_WORKER_EXTENSION = "rl_engine.integrations.hy41_flash.live_sync_smoke.Hy41I4WorkerExtension"


class VllmHy41RolloutWorker:
    """Live vLLM rollout adapter wired directly to RFC #1408 row 25 (PR #1470).

    Uses real ``vllm.LLM`` with ``RL_KERNEL_HY41_ROLLOUT=1``, ``Hy41WorkerLoRAManager``
    (slot read-back verification), ``Hy41I4WorkerExtension`` + ``rollout_logprobs``
    (worker-side FP32 sampler ledger and direct per-rank runtime/ACK RPCs), and
    ``reset_prefix_cache()`` + ``cache_salt``.
    """

    def __init__(
        self,
        *,
        llm: Any,
        base_model_digest: str,
        mode: str | RLKernelMode = RLKernelMode.OFF,
        owns_engine: bool = True,
    ) -> None:
        from rl_engine.integrations.hy41_flash import rollout_logprobs

        self.llm = llm
        self.base_model_digest = str(base_model_digest)
        self.policy, _ = propagate_rl_kernel_mode(mode)
        self._owns_engine = bool(owns_engine)
        layouts = list(self.llm.collective_rpc("rlk_model_layout"))
        if not layouts:
            raise Hy41LiveSmokeError("vLLM collective_rpc('rlk_model_layout') returned no ranks.")
        self.model_classes = tuple(str(row[0]) for row in layouts)
        runtime_infos = list(self.llm.collective_rpc("rlk_worker_runtime_info"))
        if len(runtime_infos) != len(layouts):
            raise Hy41LiveSmokeError(
                f"vLLM collective_rpc('rlk_worker_runtime_info') returned {len(runtime_infos)} "
                f"ranks, expected {len(layouts)}."
            )
        self.worker_runtime_info: tuple[dict[str, Any], ...] = tuple(
            dict(row) for row in runtime_infos
        )
        self.ranks = tuple(int(row["rank"]) for row in self.worker_runtime_info)
        self.worker_envs_by_rank: dict[int, dict[str, str]] = {}
        self._boot_worker_base_digests: dict[int, str] = {}
        for row in self.worker_runtime_info:
            w_rank = int(row["rank"])
            r_mode = row.get("rl_kernel_mode")
            if r_mode is None or str(r_mode).strip() == "":
                raise ModePropagationError(
                    f"vLLM worker rank {row.get('rank')} (pid={row.get('pid')}) did not "
                    "receive RL_KERNEL_MODE in its process environment."
                )
            worker_env = {"RL_KERNEL_MODE": str(r_mode)}
            verify_cross_component_mode_propagation(
                {"RL_KERNEL_MODE": self.policy.mode.value}, worker_env
            )
            self.worker_envs_by_rank[w_rank] = worker_env
            boot_base = str(row.get("worker_base_weights_digest") or "")
            if boot_base:
                self._boot_worker_base_digests[w_rank] = boot_base
        self.worker_env = dict(self.worker_envs_by_rank[self.ranks[0]])
        self._active_artifact: PublishedAdapterArtifact | None = None
        self._active_lora_request: Any = None
        self.cache_invalidation_count = 0
        rollout_logprobs.enable(self.llm)

    def query_runtime_info(self) -> list[dict[str, Any]]:
        """Collect live runtime mode, PID, and installed LoRA IDs directly from every worker."""
        if self.llm is None:
            return list(self.worker_runtime_info)
        return [dict(row) for row in self.llm.collective_rpc("rlk_worker_runtime_info")]

    @classmethod
    def from_checkpoint(
        cls,
        *,
        hf_model_path: str | Path,
        base_model_digest: str,
        plugin_work_dir: str | Path,
        tensor_parallel_size: int = 1,
        enable_expert_parallel: bool = False,
        language_model_only: bool = True,
        max_lora_rank: int = 8,
        max_loras: int = 2,
        max_model_len: int = 1024,
        gpu_memory_utilization: float = 0.25,
        mode: str | RLKernelMode = RLKernelMode.OFF,
        worker_extension_cls: str = HY41_I4_WORKER_EXTENSION,
    ) -> VllmHy41RolloutWorker:
        """Start a real ``vllm.LLM`` engine with propagated ``RL_KERNEL_MODE`` & PR #1470."""
        if isinstance(max_loras, bool) or not isinstance(max_loras, int) or max_loras < 2:
            raise Hy41LiveSmokeError(
                f"max_loras must be an integer >= 2 for atomic hot-swap, got {max_loras!r}."
            )
        repo_root, plugin_dir = _ensure_vllm_plugin_path(Path(plugin_work_dir) / "vllm_plugin")
        prev_rollout = os.environ.get("RL_KERNEL_HY41_ROLLOUT")
        prev_mp = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
        prev_pp = os.environ.get("PYTHONPATH")
        os.environ["RL_KERNEL_HY41_ROLLOUT"] = "1"
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        parts = [repo_root, plugin_dir] + ([prev_pp] if prev_pp else [])
        os.environ["PYTHONPATH"] = os.pathsep.join(parts)
        inserted_plugin_path = False
        if plugin_dir not in sys.path:
            sys.path.insert(0, plugin_dir)
            inserted_plugin_path = True

        try:
            from vllm import LLM

            with scoped_rl_kernel_mode(mode):
                llm = LLM(
                    model=str(Path(hf_model_path).resolve()),
                    tensor_parallel_size=int(tensor_parallel_size),
                    enable_expert_parallel=bool(enable_expert_parallel),
                    skip_tokenizer_init=True,
                    language_model_only=bool(language_model_only),
                    dtype="bfloat16",
                    enable_lora=True,
                    max_lora_rank=int(max_lora_rank),
                    max_loras=int(max_loras),
                    max_cpu_loras=max(4, int(max_loras) * 2),
                    max_model_len=int(max_model_len),
                    max_num_seqs=8,
                    enable_prefix_caching=True,
                    gpu_memory_utilization=float(gpu_memory_utilization),
                    enforce_eager=True,
                    worker_extension_cls=worker_extension_cls,
                )
        finally:
            if inserted_plugin_path:
                with_removed = [p for p in sys.path if p != plugin_dir]
                sys.path[:] = with_removed
            if prev_rollout is None:
                os.environ.pop("RL_KERNEL_HY41_ROLLOUT", None)
            else:
                os.environ["RL_KERNEL_HY41_ROLLOUT"] = prev_rollout
            if prev_mp is None:
                os.environ.pop("VLLM_WORKER_MULTIPROC_METHOD", None)
            else:
                os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = prev_mp
            if prev_pp is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = prev_pp

        try:
            return cls(
                llm=llm,
                base_model_digest=base_model_digest,
                mode=mode,
                owns_engine=True,
            )
        except BaseException:
            engine = getattr(llm, "llm_engine", None)
            core = getattr(engine, "engine_core", None)
            if core is not None and callable(getattr(core, "shutdown", None)):
                core.shutdown()
            raise

    def shutdown(self) -> None:
        if self._owns_engine and self.llm is not None:
            self.llm.llm_engine.engine_core.shutdown()
            self.llm = None

    def apply_adapter_and_invalidate(self, artifact: PublishedAdapterArtifact) -> list[RankAck]:
        """Load versioned PEFT LoRA, reset prefix cache, collect per-worker ACKs via RPC."""
        from vllm.lora.request import LoRARequest

        if self.llm is None:
            raise PublishBarrierError("vLLM rollout worker has been shut down.")

        computed_digest = compute_adapter_digest(artifact.adapter_dir)
        if computed_digest != artifact.adapter_digest:
            raise PublishBarrierError(
                f"vLLM rollout digest verification failed on disk: "
                f"{computed_digest[:12]} != {artifact.adapter_digest[:12]}."
            )

        lora_req = LoRARequest(
            lora_name=f"{artifact.adapter_name}_v{artifact.adapter_version}",
            lora_int_id=int(artifact.adapter_version) + 1,
            lora_path=artifact.adapter_dir,
        )
        # Triggers PR #1470 Hy41WorkerLoRAManager check_adapter + GPU slot read-back.
        added = self.llm.llm_engine.add_lora(lora_req)
        if added is not True:
            raise PublishBarrierError(
                f"vLLM add_lora returned {added!r} for adapter {lora_req.lora_name!r} "
                f"(v{artifact.adapter_version}, id={lora_req.lora_int_id}); "
                "refusing to advance active version or emit ACK."
            )

        def _rollback_lora() -> None:
            remove_lora = getattr(self.llm.llm_engine, "remove_lora", None)
            if callable(remove_lora):
                remove_lora(lora_req.lora_int_id)

        try:
            reset_ok = self.llm.reset_prefix_cache()
            if reset_ok is not True:
                raise PublishBarrierError(
                    f"vLLM reset_prefix_cache returned {reset_ok!r} after loading "
                    f"{lora_req.lora_name!r} (v{artifact.adapter_version}); "
                    "refusing to advance active version or emit ACK."
                )

            # Collect weight-bound installed adapter verification and executed RL_KERNEL_MODE
            # directly from EVERY spawned worker process BEFORE mutating any local state!
            worker_reports = list(
                self.llm.collective_rpc(
                    "rlk_verify_installed_adapter",
                    args=(
                        int(lora_req.lora_int_id),
                        str(artifact.adapter_dir),
                        int(artifact.adapter_version),
                        str(artifact.cache_salt),
                    ),
                )
            )
            if len(worker_reports) != len(self.ranks):
                raise PublishBarrierError(
                    f"Worker verification returned {len(worker_reports)} reports, "
                    f"expected {len(self.ranks)}."
                )

            seen_ranks: set[int] = set()
            acks: list[RankAck] = []
            for rep in worker_reports:
                w_rank = int(rep["rank"])
                if w_rank not in self.ranks or w_rank in seen_ranks:
                    raise PublishBarrierError(
                        f"Unexpected or duplicate worker rank {w_rank} in verification report."
                    )
                seen_ranks.add(w_rank)
                if rep.get("installed") is not True or rep.get("weights_verified") is not True:
                    raise PublishBarrierError(
                        f"vLLM worker rank {w_rank} failed installed-weight verification "
                        f"(installed={rep.get('installed')!r}, "
                        f"weights_verified={rep.get('weights_verified')!r}, "
                        f"error={rep.get('error', '')!r}) for lora_int_id={lora_req.lora_int_id}."
                    )
                if rep.get("unmerged") is not True:
                    raise PublishBarrierError(
                        f"vLLM worker rank {w_rank} reported unmerged={rep.get('unmerged')!r}; "
                        "refusing merged weights."
                    )
                rep_ver = int(rep.get("adapter_version", -1))
                if rep_ver != int(artifact.adapter_version):
                    raise PublishBarrierError(
                        f"vLLM worker rank {w_rank} adapter_version mismatch: "
                        f"got v{rep_ver}, expected v{artifact.adapter_version}."
                    )
                rep_digest = str(rep.get("adapter_digest") or "")
                if rep_digest != artifact.adapter_digest:
                    raise PublishBarrierError(
                        f"vLLM worker rank {w_rank} adapter_digest mismatch: "
                        f"got {rep_digest[:12]!r}, expected {artifact.adapter_digest[:12]!r}."
                    )
                rep_salt = str(rep.get("cache_salt") or "")
                if rep_salt != artifact.cache_salt:
                    raise PublishBarrierError(
                        f"vLLM worker rank {w_rank} cache_salt mismatch: "
                        f"{rep_salt!r} != {artifact.cache_salt!r}."
                    )
                live_w_digest = str(rep.get("installed_weights_digest") or "")
                if not _SHA256_HEX_RE.fullmatch(live_w_digest):
                    raise PublishBarrierError(
                        f"vLLM worker rank {w_rank} returned invalid installed_weights_digest "
                        f"{live_w_digest!r} (expected 64-char hex SHA-256)."
                    )
                if "base_weights_intact" in rep and rep.get("base_weights_intact") is not True:
                    raise PublishBarrierError(
                        f"vLLM worker rank {w_rank} reported frozen base-weight mutation "
                        f"(error={rep.get('error', '')!r})."
                    )
                worker_base_digest = str(rep.get("worker_base_weights_digest") or "")
                boot_base = self._boot_worker_base_digests.get(w_rank, "")
                if boot_base:
                    if not _SHA256_HEX_RE.fullmatch(worker_base_digest):
                        raise PublishBarrierError(
                            f"vLLM worker rank {w_rank} returned invalid "
                            f"worker_base_weights_digest {worker_base_digest!r}."
                        )
                    if worker_base_digest != boot_base:
                        raise PublishBarrierError(
                            f"vLLM worker rank {w_rank} live base weights drifted: "
                            f"{worker_base_digest[:12]} != boot {boot_base[:12]}."
                        )
                manifest_base = str(rep.get("manifest_base_model_digest") or "")
                if manifest_base and manifest_base != self.base_model_digest:
                    raise PublishBarrierError(
                        f"vLLM worker rank {w_rank} manifest base_model_digest mismatch: "
                        f"{manifest_base[:12]} != {self.base_model_digest[:12]}."
                    )
                if artifact.base_model_digest != self.base_model_digest:
                    raise PublishBarrierError(
                        f"vLLM worker rank {w_rank} artifact base_model_digest mismatch: "
                        f"{artifact.base_model_digest[:12]} != {self.base_model_digest[:12]}."
                    )
                w_mode_raw = str(rep.get("rl_kernel_mode") or "").strip()
                try:
                    w_policy = rl_kernel_mode_policy(w_mode_raw) if w_mode_raw else None
                except (RuntimeError, ValueError):
                    w_policy = None
                if w_policy is None or w_policy.mode != self.policy.mode:
                    raise PublishBarrierError(
                        f"vLLM worker rank {w_rank} reported invalid RL_KERNEL_MODE={w_mode_raw!r} "
                        f"(expected {self.policy.mode.value!r}) during ACK."
                    )
                acks.append(
                    RankAck(
                        rank=w_rank,
                        adapter_version=rep_ver,
                        adapter_digest=rep_digest,
                        base_model_digest=manifest_base or self.base_model_digest,
                        cache_invalidated=True,
                        cache_salt=rep_salt,
                        unmerged=True,
                        executed_mode=w_policy.mode.value,
                        installed_weights_digest=live_w_digest,
                        worker_base_weights_digest=worker_base_digest,
                    )
                )
        except BaseException:
            _rollback_lora()
            raise

        prev_lora_req = self._active_lora_request
        self.cache_invalidation_count += 1
        self._active_artifact = artifact
        self._active_lora_request = lora_req
        # Evict superseded GPU LoRA slot AFTER the new version has passed ACK & cache reset so
        # monotonic multi-version publishes (v0 -> v1 -> v2 -> ...) never exhaust max_loras slots.
        if prev_lora_req is not None and int(prev_lora_req.lora_int_id) != int(
            lora_req.lora_int_id
        ):
            remove_lora = getattr(self.llm.llm_engine, "remove_lora", None)
            if callable(remove_lora):
                remove_lora(int(prev_lora_req.lora_int_id))
        return acks

    def sample_batch(
        self,
        prompts: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        coordinator: AdapterPublishCoordinator,
        expected_version: int,
        temperature: float = 1.0,
        seed: int = 7,
        auditor: Hy41ModeAuditor | None = None,
    ) -> tuple[list[list[int]], list[RolloutSampleRecord], dict[str, WorkerLedgerEntry]]:
        """Sample responses from real vLLM after passing the ACK & prefix-cache barrier."""
        from vllm import SamplingParams

        from rl_engine.integrations.hy41_flash import rollout_logprobs

        if self._active_artifact is None or self._active_lora_request is None:
            raise PublishBarrierError("vLLM rollout worker has no active adapter loaded.")
        receipt = coordinator.assert_ready_for_sampling(
            expected_version=expected_version,
            cache_salt=self._active_artifact.cache_salt,
        )
        art = receipt.artifact
        if (
            art.adapter_digest != self._active_artifact.adapter_digest
            or art.adapter_version != self._active_artifact.adapter_version
        ):
            raise PublishBarrierError(
                f"vLLM worker active adapter (v{self._active_artifact.adapter_version}, "
                f"{self._active_artifact.adapter_digest[:12]}) != committed "
                f"(v{art.adapter_version}, {art.adapter_digest[:12]})."
            )
        if auditor is not None:
            strict_requested = auditor.policy.provider_mode == "strict"
            auditor.record_dispatch(
                "rollout",
                "vllm_hy41_flash_decode",
                requested_backend="rl_kernel_strict" if strict_requested else "vllm_native",
                executed_backend="vllm_native",
                is_fallback=strict_requested,
                fallback_reason=(
                    "Native vLLM rollout does not bind Strict RL-Kernel operators"
                    if strict_requested
                    else ""
                ),
                used_rl_kernel=False,
            )

        vllm_prompts = [
            {"prompt_token_ids": [int(t) for t in p], "cache_salt": art.cache_salt} for p in prompts
        ]
        params = SamplingParams(
            max_tokens=int(max_new_tokens),
            temperature=float(temperature),
            seed=int(seed),
            logprobs=0,
            ignore_eos=True,
        )
        outputs = self.llm.generate(
            vllm_prompts,
            params,
            lora_request=self._active_lora_request,
            use_tqdm=False,
        )
        # Collect & verify against vLLM worker's sampler-side FP32 LogprobLedger (PR #1470).
        raw_records = rollout_logprobs.collect(self.llm, outputs, drop=True)
        expected_adapter_id = int(self._active_lora_request.lora_int_id)
        responses: list[list[int]] = []
        records: list[RolloutSampleRecord] = []
        ledger_out: dict[str, WorkerLedgerEntry] = {}
        for prompt, rec in zip(prompts, raw_records, strict=True):
            rec_aid = getattr(rec, "adapter_id", None)
            if rec_aid is not None and int(rec_aid) != expected_adapter_id:
                raise Hy41LiveSmokeError(
                    f"vLLM ledger recorded adapter_id={rec_aid} for request {rec.request_id!r}, "
                    f"expected active lora_int_id={expected_adapter_id}."
                )
            tok_tuple = tuple(int(t) for t in rec.token_ids)
            entry = WorkerLedgerEntry(
                capture_id=rec.capture_id,
                token_ids=tok_tuple,
                logprobs_bytes=rec.logprobs,
                adapter_version=art.adapter_version,
                adapter_digest=art.adapter_digest,
            )
            ledger_out[rec.request_id] = entry
            responses.append(list(tok_tuple))
            records.append(
                RolloutSampleRecord(
                    request_id=rec.request_id,
                    prompt_ids=tuple(int(t) for t in prompt),
                    token_ids=tok_tuple,
                    logprobs_bytes=rec.logprobs,
                    adapter_version=art.adapter_version,
                    adapter_digest=art.adapter_digest,
                    capture_id=rec.capture_id,
                )
            )
        return responses, records, ledger_out

    def score_trajectories(
        self,
        prompts: Sequence[Sequence[int]],
        responses: Sequence[Sequence[int]],
        *,
        coordinator: AdapterPublishCoordinator,
        expected_version: int,
    ) -> list[list[float]]:
        """Score fixed responses under the active vLLM adapter via ``prompt_logprobs=0``."""
        from vllm import SamplingParams

        from rl_engine.integrations.hy41_flash import rollout_logprobs

        if self._active_artifact is None or self._active_lora_request is None:
            raise PublishBarrierError("vLLM rollout worker has no active adapter loaded.")
        receipt = coordinator.assert_ready_for_sampling(
            expected_version=expected_version,
            cache_salt=self._active_artifact.cache_salt,
        )
        art = receipt.artifact
        if (
            art.adapter_digest != self._active_artifact.adapter_digest
            or art.adapter_version != self._active_artifact.adapter_version
        ):
            raise PublishBarrierError(
                f"vLLM worker active adapter (v{self._active_artifact.adapter_version}, "
                f"{self._active_artifact.adapter_digest[:12]}) != committed "
                f"(v{art.adapter_version}, {art.adapter_digest[:12]})."
            )
        params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
        scored_rows: list[list[float]] = []
        scored_req_ids: list[str] = []
        for idx, (prompt, resp) in enumerate(zip(prompts, responses, strict=True)):
            p_ids = [int(t) for t in prompt]
            r_ids = [int(t) for t in resp]
            if not p_ids or not r_ids:
                raise Hy41LiveSmokeError(
                    f"score_trajectories row {idx} has empty prompt ({len(p_ids)}) "
                    f"or response ({len(r_ids)})."
                )
            full_ids = p_ids + r_ids
            out = self.llm.generate(
                {"prompt_token_ids": full_ids, "cache_salt": art.cache_salt},
                params,
                lora_request=self._active_lora_request,
                use_tqdm=False,
            )[0]
            scored_req_ids.append(out.request_id)
            if out.prompt_logprobs is None or len(out.prompt_logprobs) != len(full_ids):
                raise Hy41LiveSmokeError(
                    f"vLLM score_trajectories row {idx} returned invalid prompt_logprobs."
                )
            p_len = len(p_ids)
            resp_lps: list[float] = []
            for pos, (tok, step) in enumerate(zip(r_ids, out.prompt_logprobs[p_len:], strict=True)):
                if step is None or tok not in step:
                    raise Hy41LiveSmokeError(
                        f"vLLM score_trajectories row {idx} pos {pos} missing logprob for token "
                        f"{tok}."
                    )
                lp = float(step[tok].logprob)
                if not math.isfinite(lp):
                    raise Hy41LiveSmokeError(
                        f"vLLM score_trajectories row {idx} pos {pos} returned non-finite logprob."
                    )
                resp_lps.append(lp)
            scored_rows.append(resp_lps)
        if scored_req_ids:
            # Drain worker sampler ledger entries created by the max_tokens=1 scoring probes.
            rollout_logprobs.read_ledger(self.llm, scored_req_ids, drop=True)
        return scored_rows


def run_hy41_vllm_live_sync_smoke(
    *,
    hf_model_path: str | Path,
    work_dir: str | Path,
    lora_targets: Sequence[str],
    prompts: Sequence[Sequence[int]],
    rewards: Sequence[float],
    n_routed_experts: int,
    layout: str = "F4-vLLM",
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    lr: float = 2e-2,
    max_new_tokens: int = 5,
    tensor_parallel_size: int = 1,
    enable_expert_parallel: bool = False,
    language_model_only: bool = True,
    max_model_len: int = 1024,
    gpu_memory_utilization: float = 0.25,
    dtype: str = "bfloat16",
    mode: str | RLKernelMode = RLKernelMode.OFF,
) -> LiveSmokeReport:
    """Execute full ``v0 -> GRPO step -> publish v1 -> fresh v1 rollout`` with REAL vLLM."""
    from verl.workers.utils.padding import no_padding_2_padding

    from rl_engine.integrations.hy41_flash.grpo_step_runner import (
        GrpoLossConfig,
        build_verl_grpo_batch,
        run_hy41_grpo_step,
    )
    from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
        compute_base_model_digest,
        export_unmerged_lora_adapter,
    )
    from rl_engine.integrations.hy41_flash.verl_mlite_actor import (
        Hy41VerlMliteActorConfig,
        build_verl_mlite_actor_engine,
    )

    work_root = Path(work_dir)
    work_root.mkdir(parents=True, exist_ok=True)
    auditor = Hy41ModeAuditor(mode)
    strict_requested = auditor.policy.provider_mode == "strict"

    with scoped_rl_kernel_mode(auditor.mode):
        actor_cfg = Hy41VerlMliteActorConfig(
            hf_model_path=str(hf_model_path),
            lora_targets=tuple(lora_targets),
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lr=lr,
            weight_decay=0.0,
            clip_grad=1.0,
            total_training_steps=4,
            dtype=dtype,
            n_routed_experts=n_routed_experts,
        )
        actor_engine = build_verl_mlite_actor_engine(actor_cfg, initialize=True)
        base_digest = compute_base_model_digest(actor_engine.module)
        cfg_fp = actor_engine.handle._extras["model_cfg"].config_fingerprint()

        worker = VllmHy41RolloutWorker.from_checkpoint(
            hf_model_path=hf_model_path,
            base_model_digest=base_digest,
            plugin_work_dir=work_root,
            tensor_parallel_size=tensor_parallel_size,
            enable_expert_parallel=enable_expert_parallel,
            language_model_only=language_model_only,
            max_lora_rank=max(8, int(lora_rank)),
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            mode=auditor.mode,
        )
        try:
            # Verify actor's real process env matches EVERY spawned vLLM worker's real env.
            for r_env in worker.worker_envs_by_rank.values():
                verify_cross_component_mode_propagation(os.environ, r_env)
            coordinator = AdapterPublishCoordinator(
                expected_ranks=worker.ranks,
                base_model_digest=base_digest,
            )

            # 1. Export & publish v0 unmerged adapter -> vLLM loads & verifies GPU LoRA -> ACK.
            v0_dir = work_root / "adapter_v0"
            v0_manifest = export_unmerged_lora_adapter(
                actor_engine.module,
                v0_dir,
                adapter_version=0,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                base_model_digest=base_digest,
                config_fingerprint=cfg_fp,
                global_step=0,
                n_routed_experts=n_routed_experts,
                model_config=actor_engine.handle._extras.get("model_cfg"),
            )
            v0_receipt = coordinator.publish_and_apply_to_workers(
                [worker], v0_dir, adapter_version=0, step=0
            )
            for ack in v0_receipt.acks:
                verify_cross_component_mode_propagation(
                    os.environ, {"RL_KERNEL_MODE": ack.executed_mode}
                )

            # 2. Sample v0 rollouts from real vLLM & verify worker-side FP32 sampler ledger.
            v0_responses, v0_records, v0_ledger = worker.sample_batch(
                prompts,
                max_new_tokens=max_new_tokens,
                coordinator=coordinator,
                expected_version=0,
                temperature=1.0,
                seed=7,
                auditor=auditor,
            )

            # 3. Run real verl + MegatronLiteEngine GRPO step on vLLM's v0 rollouts -> export v1.
            auditor.record_dispatch(
                "actor",
                "hy41_verl_mlite_grpo_step",
                requested_backend="rl_kernel_strict" if strict_requested else "native_eager",
                executed_backend="native_eager",
                is_fallback=strict_requested,
                fallback_reason=(
                    "Native I4 actor does not bind Strict RL-Kernel operators"
                    if strict_requested
                    else ""
                ),
                used_rl_kernel=False,
            )
            batch_v0 = build_verl_grpo_batch(prompts, v0_responses, rewards, temperature=1.0)
            v1_dir = work_root / "adapter_v1"
            reset_backward_runtime()
            step_res = run_hy41_grpo_step(
                actor_engine,
                batch_v0,
                step=1,
                adapter_export_dir=v1_dir,
                adapter_version=1,
                base_model_digest=base_digest,
                config_fingerprint=cfg_fp,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                n_routed_experts=n_routed_experts,
                loss_cfg=GrpoLossConfig(clip_ratio=0.2),
                expected_lora_targets=lora_targets,
            )
            auditor.observe_backward_runtime()
            assert step_res.adapter_manifest is not None

            v0_row_keys = [
                (r.resolved_target_id(), r.adapter_version, r.reasoning_effort) for r in v0_records
            ]
            v0_drift = build_three_view_drift_report(
                adapter_version=0,
                adapter_digest=v0_manifest.adapter_digest,
                rollout_records=v0_records,
                rollout_ledger=v0_ledger,
                old_policy_log_probs=step_res.old_log_probs,
                grad_actor_log_probs=step_res.actor_log_probs,
                response_mask=step_res.response_mask,
                old_policy_capture_id=step_res.old_policy_capture_id,
                grad_actor_capture_id=step_res.grad_actor_capture_id,
                actor_row_keys=v0_row_keys,
            )

            # 4. Publish v1 adapter -> real vLLM loads v1, resets prefix cache, worker ACKs.
            v1_receipt = coordinator.publish_and_apply_to_workers(
                [worker], v1_dir, adapter_version=1, step=1
            )
            for ack in v1_receipt.acks:
                verify_cross_component_mode_propagation(
                    os.environ, {"RL_KERNEL_MODE": ack.executed_mode}
                )

            # 5. Fresh v1 rollout on real vLLM + measure v0->v1 logprob shift on v0 trajectories.
            v1_responses, v1_records, v1_ledger = worker.sample_batch(
                prompts,
                max_new_tokens=max_new_tokens,
                coordinator=coordinator,
                expected_version=1,
                temperature=1.0,
                seed=11,
                auditor=auditor,
            )
            v1_on_v0_lps = worker.score_trajectories(
                prompts, v0_responses, coordinator=coordinator, expected_version=1
            )
            v0_lp_vec = torch.tensor(
                [v for r in v0_records for v in r.values()], dtype=torch.float32
            )
            v1_on_v0_vec = torch.tensor(
                [v for row in v1_on_v0_lps for v in row], dtype=torch.float32
            )
            v0_vs_v1_shift = float((v1_on_v0_vec - v0_lp_vec).abs().max().item())
            if not math.isfinite(v0_vs_v1_shift) or v0_vs_v1_shift <= 0.0:
                raise Hy41LiveSmokeError(
                    f"Real vLLM v1 rollout produced invalid log-prob shift ({v0_vs_v1_shift}) "
                    "relative to v0."
                )

            # 6. Compute v1 actor old-policy & grad-actor views on vLLM's fresh v1 trajectories.
            batch_v1 = build_verl_grpo_batch(prompts, v1_responses, rewards, temperature=1.0)
            with actor_engine.eval_mode():
                v1_old_out = actor_engine.forward_backward_batch(
                    batch_v1, loss_function=None, forward_only=True
                )
            v1_old_lp = (
                no_padding_2_padding(v1_old_out["model_output"]["log_probs"], batch_v1)
                .detach()
                .float()
            )
            v1_grad_captured: list[torch.Tensor] = []

            def _capture_grad_actor(
                model_output: dict[str, torch.Tensor], data: Any, dp_group: Any = None
            ):
                del dp_group
                lp = no_padding_2_padding(model_output["log_probs"], data)
                v1_grad_captured.append(lp.detach().float().clone())
                return (lp * 0.0).sum(), {}

            with actor_engine.train_mode():
                actor_engine.optimizer_zero_grad()
                actor_engine.forward_backward_batch(
                    batch_v1, loss_function=_capture_grad_actor, forward_only=False
                )
                actor_engine.optimizer_zero_grad()

            v1_row_keys = [
                (r.resolved_target_id(), r.adapter_version, r.reasoning_effort) for r in v1_records
            ]
            v1_drift = build_three_view_drift_report(
                adapter_version=1,
                adapter_digest=step_res.adapter_manifest.adapter_digest,
                rollout_records=v1_records,
                rollout_ledger=v1_ledger,
                old_policy_log_probs=v1_old_lp,
                grad_actor_log_probs=v1_grad_captured[0],
                response_mask=batch_v1["padded_response_mask"],
                old_policy_capture_id=f"old_policy:v1:{uuid.uuid4().hex[:10]}",
                grad_actor_capture_id=f"grad_actor:v1:{uuid.uuid4().hex[:10]}",
                actor_row_keys=v1_row_keys,
            )

            mode_summary = auditor.summary()
            mode_summary["worker_runtime_info"] = worker.query_runtime_info()

            return LiveSmokeReport(
                contract=CONTRACT,
                layout=layout,
                v0_adapter_digest=v0_manifest.adapter_digest,
                v1_adapter_digest=step_res.adapter_manifest.adapter_digest,
                v0_ack_ranks=tuple(a.rank for a in v0_receipt.acks),
                v1_ack_ranks=tuple(a.rank for a in v1_receipt.acks),
                v1_invalidated_digests=v1_receipt.invalidated_digests,
                grpo_loss=step_res.loss,
                grpo_grad_norm=step_res.grad_norm,
                lora_max_abs_delta=step_res.lora_max_abs_delta,
                v0_drift=v0_drift,
                v1_drift=v1_drift,
                v0_vs_v1_rollout_logprob_shift=v0_vs_v1_shift,
                mode_audit=mode_summary,
            )
        finally:
            worker.shutdown()


__all__ = [
    "CONTRACT",
    "HY41_I4_WORKER_EXTENSION",
    "Hy41I4WorkerExtension",
    "Hy41LiveSmokeError",
    "LiveSmokeReport",
    "LogicalTokenKey",
    "LogprobDriftStats",
    "NativeHy41RolloutWorker",
    "RolloutSampleRecord",
    "ThreeViewDriftReport",
    "VllmHy41RolloutWorker",
    "WorkerLedgerEntry",
    "build_three_view_drift_report",
    "compute_pairwise_drift",
    "pack_fp32_logprobs",
    "run_hy41_live_sync_smoke",
    "run_hy41_vllm_live_sync_smoke",
    "verify_rollout_source",
]
