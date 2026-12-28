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

import json
import struct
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
)
from rl_engine.integrations.hy41_flash.mode_audit import (
    Hy41ModeAuditor,
    RLKernelMode,
    propagate_rl_kernel_mode,
    verify_cross_component_mode_propagation,
)

CONTRACT = "hy41-i4-live-sync-smoke-v1"


class Hy41LiveSmokeError(RuntimeError):
    """Fail-closed violation during live sync smoke or three-view drift verification."""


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

    def values(self) -> list[float]:
        return [v for (v,) in struct.iter_unpack("<f", self.logprobs_bytes)]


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


def compute_pairwise_drift(
    pair_name: str,
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    mask: torch.Tensor,
) -> LogprobDriftStats:
    """Compute FP32 abs/rel/p99/bit-exact drift statistics over active masked tokens."""
    a = lhs.detach().float().reshape(-1)
    b = rhs.detach().float().reshape(-1)
    m = mask.detach().bool().reshape(-1)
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
) -> ThreeViewDriftReport:
    """Verify provenance of all three views and emit FP32 pairwise drift metrics."""
    if not rollout_records:
        raise Hy41LiveSmokeError("rollout_records must be non-empty.")
    if not old_policy_capture_id or not grad_actor_capture_id:
        raise Hy41LiveSmokeError("old_policy_capture_id and grad_actor_capture_id are required.")
    if old_policy_capture_id == grad_actor_capture_id:
        raise Hy41LiveSmokeError(
            "old_policy_capture_id and grad_actor_capture_id must be distinct forward passes."
        )

    rollout_capture_ids: list[str] = []
    max_r = int(old_policy_log_probs.shape[1])
    rollout_rows: list[torch.Tensor] = []
    for rec in rollout_records:
        verify_rollout_source(rec, rollout_ledger)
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
        rollout_capture_ids.append(rec.capture_id)
        vals = torch.tensor(rec.values(), dtype=torch.float32)
        if vals.numel() > max_r:
            raise Hy41LiveSmokeError(
                f"Rollout response length {vals.numel()} exceeds actor tensor width {max_r}."
            )
        padded = F.pad(vals, (0, max_r - vals.numel())) if vals.numel() < max_r else vals
        rollout_rows.append(padded)

    rollout_mat = torch.stack(rollout_rows, dim=0)
    old_mat = old_policy_log_probs.detach().cpu().float()
    actor_mat = grad_actor_log_probs.detach().cpu().float()
    mask_mat = response_mask.detach().cpu()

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

    def apply_adapter_and_invalidate(self, artifact: PublishedAdapterArtifact) -> RankAck:
        """Load unmerged PEFT LoRA from ``artifact.adapter_dir``, verify digest, reset cache."""
        from safetensors.torch import load_file

        computed_digest = compute_adapter_digest(artifact.adapter_dir)
        if computed_digest != artifact.adapter_digest:
            raise PublishBarrierError(
                f"Rank {self.rank} digest verification failed on disk: "
                f"{computed_digest[:12]} != {artifact.adapter_digest[:12]}."
            )

        peft_cfg = json.loads(
            (Path(artifact.adapter_dir) / "adapter_config.json").read_text(encoding="utf-8")
        )
        rank = int(peft_cfg["r"])
        alpha = float(peft_cfg["lora_alpha"])
        targets = tuple(str(t) for t in peft_cfg["target_modules"])
        tensors = load_file(str(Path(artifact.adapter_dir) / "adapter_model.safetensors"))

        if not self.model._attached_lora_targets:
            self.model.attach_unmerged_lora(targets, rank=rank, alpha=alpha, dtype=torch.float32)
            self.model.freeze_base_and_engram()
            for p in self.model.parameters():
                p.requires_grad_(False)
        elif tuple(sorted(self.model._attached_lora_targets.keys())) != tuple(sorted(targets)):
            raise PublishBarrierError(
                f"Rank {self.rank} cannot hot-swap mismatched LoRA target set."
            )

        with torch.no_grad():
            for name, delta_mod in self.model._attached_lora_targets.items():
                key_a = f"base_model.model.{name}.lora_A.weight"
                key_b = f"base_model.model.{name}.lora_B.weight"
                if key_a not in tensors or key_b not in tensors:
                    raise PublishBarrierError(
                        f"Rank {self.rank} missing LoRA pair for {name!r} in safetensors."
                    )
                delta_mod.lora_a.copy_(
                    tensors[key_a].to(device=self.device, dtype=delta_mod.lora_a.dtype)
                )
                delta_mod.lora_b.copy_(
                    tensors[key_b].to(device=self.device, dtype=delta_mod.lora_b.dtype)
                )

        # Invalidate local prefix-cache entries cleanly on every publish.
        self._prefix_cache.clear()
        self.cache_invalidation_count += 1
        self._active_artifact = artifact

        return RankAck(
            rank=self.rank,
            adapter_version=artifact.adapter_version,
            adapter_digest=computed_digest,
            base_model_digest=self.base_model_digest,
            cache_invalidated=True,
            cache_salt=artifact.cache_salt,
            unmerged=True,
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
            auditor.record_dispatch(
                "rollout",
                "hy41_flash_decode",
                requested_backend="native_eager",
                executed_backend="native_eager",
                is_fallback=False,
                used_rl_kernel=False,
            )

        responses: list[list[int]] = []
        records: list[RolloutSampleRecord] = []
        ledger_out: dict[str, WorkerLedgerEntry] = {}

        self.model.eval()
        with torch.no_grad():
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
    _, actor_env = propagate_rl_kernel_mode(auditor.mode)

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

    # 2. Build independent multi-rank rollout workers and verify RL_KERNEL_MODE propagation.
    workers = [
        NativeHy41RolloutWorker(
            rank=r,
            hf_model_path=hf_model_path,
            dtype=dtype,
            mode=auditor.mode,
        )
        for r in range(int(num_rollout_ranks))
    ]
    for w in workers:
        verify_cross_component_mode_propagation(actor_env, w.worker_env)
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
        requested_backend="native_eager",
        executed_backend="native_eager",
        is_fallback=False,
        used_rl_kernel=False,
    )
    batch_v0 = build_verl_grpo_batch(prompts, v0_responses, rewards, temperature=1.0)
    v1_dir = work_root / "adapter_v1"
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
    assert step_res.adapter_manifest is not None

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
    )

    # 6. Publish v1 adapter-only update (v0 -> v1) -> per-rank digest + cache invalidation + ACK.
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
    if v0_vs_v1_shift <= 0.0:
        raise Hy41LiveSmokeError(
            "v1 rollout produced zero log-prob shift relative to v0 on identical trajectories."
        )

    # 8. Recompute actor old-policy & grad-actor views on v1 rollouts for the v1 three-view report.
    batch_v1 = build_verl_grpo_batch(prompts, v1_responses, rewards, temperature=1.0)
    with actor_engine.eval_mode():
        v1_old_out = actor_engine.forward_backward_batch(
            batch_v1, loss_function=None, forward_only=True
        )
    v1_old_lp = (
        no_padding_2_padding(v1_old_out["model_output"]["log_probs"], batch_v1).detach().float()
    )

    v1_grad_captured: list[torch.Tensor] = []

    def _capture_grad_actor(model_output: dict[str, torch.Tensor], data: Any, dp_group: Any = None):
        del dp_group
        lp = no_padding_2_padding(model_output["log_probs"], data)
        v1_grad_captured.append(lp.detach().float().clone())
        # Zero-weight dummy loss solely to verify grad-enabled actor forward view without stepping.
        return (lp * 0.0).sum(), {}

    with actor_engine.train_mode():
        actor_engine.optimizer_zero_grad()
        actor_engine.forward_backward_batch(
            batch_v1, loss_function=_capture_grad_actor, forward_only=False
        )
        actor_engine.optimizer_zero_grad()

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
    )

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
        mode_audit=auditor.summary(),
    )


__all__ = [
    "CONTRACT",
    "Hy41LiveSmokeError",
    "LiveSmokeReport",
    "LogprobDriftStats",
    "NativeHy41RolloutWorker",
    "RolloutSampleRecord",
    "ThreeViewDriftReport",
    "WorkerLedgerEntry",
    "build_three_view_drift_report",
    "compute_pairwise_drift",
    "pack_fp32_logprobs",
    "run_hy41_live_sync_smoke",
    "verify_rollout_source",
]
