# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Real single-step GRPO training driver on ``verl`` + ``MegatronLiteEngine`` (RFC #1408 row 24).

Implements the exact two-pass actor contract required by I2:
1. Independent old-policy forward (``eval_mode``, ``forward_only=True``, ``no_grad``) to
   recompute FP32 ``old_log_probs`` from the actor itself — refusing bypassed or injected
   log-probs.
2. Grad-enabled actor forward + clipped GRPO surrogate loss backward + real AdamW LoRA
   optimizer step (``train_mode``, ``forward_only=False``).
3. Fail-closed verification that every frozen base & Engram tensor is bit-identical,
   LoRA tensors actually moved (refusing zero effective updates), and optional PEFT
   adapter-only export with SHA-256 ``AdapterManifest``.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
    AdapterManifest,
    FreezeAuditReport,
    Hy41TrainingIntegrationError,
    audit_frozen_base_and_engram,
    compute_base_model_digest,
    export_unmerged_lora_adapter,
    snapshot_frozen_digests,
    snapshot_lora_weights,
    verify_effective_lora_update,
    verify_frozen_weights_unchanged,
)

CONTRACT = "hy41-i2-verl-mlite-grpo-step-v1"


@dataclass(frozen=True)
class GrpoLossConfig:
    """Hyperparameters for the clipped GRPO policy-gradient surrogate objective."""

    clip_ratio: float = 0.2
    entropy_coeff: float = 0.0
    advantage_eps: float = 1e-6

    def __post_init__(self) -> None:
        if (
            isinstance(self.clip_ratio, bool)
            or not isinstance(self.clip_ratio, (int, float))
            or not math.isfinite(float(self.clip_ratio))
            or float(self.clip_ratio) <= 0.0
        ):
            raise Hy41TrainingIntegrationError(
                f"clip_ratio must be finite and > 0, got {self.clip_ratio!r}"
            )
        if (
            isinstance(self.entropy_coeff, bool)
            or not isinstance(self.entropy_coeff, (int, float))
            or not math.isfinite(float(self.entropy_coeff))
        ):
            raise Hy41TrainingIntegrationError(
                f"entropy_coeff must be finite, got {self.entropy_coeff!r}"
            )
        if (
            isinstance(self.advantage_eps, bool)
            or not isinstance(self.advantage_eps, (int, float))
            or not math.isfinite(float(self.advantage_eps))
            or float(self.advantage_eps) <= 0.0
        ):
            raise Hy41TrainingIntegrationError(
                f"advantage_eps must be finite and > 0, got {self.advantage_eps!r}"
            )


@dataclass(frozen=True)
class GrpoStepResult:
    """Structured telemetry and FP32 log-prob views from one GRPO actor step."""

    step: int
    loss: float
    grad_norm: float
    pg_clipfrac: float
    ppo_kl: float
    old_log_probs: torch.Tensor
    actor_log_probs: torch.Tensor
    response_mask: torch.Tensor
    old_vs_actor_max_abs_diff: float
    lora_max_abs_delta: float
    per_tensor_deltas: dict[str, float]
    freeze_audit: FreezeAuditReport
    adapter_manifest: AdapterManifest | None
    old_policy_capture_id: str
    grad_actor_capture_id: str


def compute_grpo_group_advantages(
    rewards: Sequence[float] | torch.Tensor,
    *,
    group_ids: Sequence[Any] | None = None,
    eps: float = 1e-6,
    allow_zero_advantage: bool = False,
) -> torch.Tensor:
    """Compute per-prompt-group normalized GRPO advantages ``(r - mean_g) / (std_g + eps)``."""
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(float(eps))
        or float(eps) <= 0.0
    ):
        raise Hy41TrainingIntegrationError(f"GRPO advantage eps must be finite > 0, got {eps!r}.")
    r = torch.as_tensor(rewards, dtype=torch.float32).reshape(-1)
    n = int(r.numel())
    if n < 2:
        raise Hy41TrainingIntegrationError(
            f"GRPO group advantage normalization requires at least 2 trajectories, got {n}."
        )
    if not bool(torch.isfinite(r).all().item()):
        raise Hy41TrainingIntegrationError("GRPO rewards must be finite.")

    if group_ids is None:
        groups: dict[Any, list[int]] = {0: list(range(n))}
    else:
        gid_list = list(group_ids)
        if len(gid_list) != n:
            raise Hy41TrainingIntegrationError(
                f"group_ids length {len(gid_list)} != rewards length {n}."
            )
        groups = {}
        for idx, gid in enumerate(gid_list):
            groups.setdefault(gid, []).append(idx)

    adv = torch.empty_like(r)
    for gid, idxs in groups.items():
        if len(idxs) < 2:
            raise Hy41TrainingIntegrationError(
                f"GRPO prompt group {gid!r} requires at least 2 trajectories, got {len(idxs)}."
            )
        idx_t = torch.tensor(idxs, dtype=torch.int64, device=r.device)
        vals = r.index_select(0, idx_t)
        mean_g = vals.mean()
        std_g = vals.std(unbiased=False)
        adv.index_copy_(0, idx_t, (vals - mean_g) / (std_g + float(eps)))

    if not allow_zero_advantage and float(adv.abs().max().item()) <= 1e-12:
        raise Hy41TrainingIntegrationError(
            "Degenerate GRPO rewards produced all-zero advantages; refusing no-op update."
        )
    return adv


def slice_nested_response_logprobs(
    nested_logprobs: torch.Tensor,
    prompt_lens: Sequence[int],
    response_lens: Sequence[int],
    max_response_len: int | None = None,
) -> torch.Tensor:
    """Slice left-shifted per-token response log-probs to padded ``[B, max_resp_len]``.

    Matches ``verl.workers.utils.padding.no_padding_2_padding`` exact indexing:
    position ``seq_offset - resp_len - 1`` predicts ``response[0]`` and
    ``seq_offset - 2`` predicts ``response[-1]``.
    """
    is_nested = bool(getattr(nested_logprobs, "is_nested", False))
    values = nested_logprobs.values() if is_nested else nested_logprobs
    if values.ndim != 1:
        raise Hy41TrainingIntegrationError(
            f"Expected 1D packed log-probs, got shape {tuple(values.shape)}."
        )
    if len(prompt_lens) != len(response_lens) or not prompt_lens:
        raise Hy41TrainingIntegrationError("prompt_lens and response_lens must be equal non-empty.")
    p_list: list[int] = []
    r_list: list[int] = []
    for p_len, r_len in zip(prompt_lens, response_lens, strict=True):
        if isinstance(p_len, bool) or isinstance(r_len, bool):
            raise Hy41TrainingIntegrationError("prompt_lens and response_lens must be ints.")
        pi, ri = int(p_len), int(r_len)
        if pi <= 0 or ri <= 0:
            raise Hy41TrainingIntegrationError(
                f"Both prompt_len and response_len must be > 0, got ({pi}, {ri})."
            )
        p_list.append(pi)
        r_list.append(ri)

    if is_nested and hasattr(nested_logprobs, "offsets"):
        jagged_lens = [int(x) for x in nested_logprobs.offsets().diff().tolist()]
        expected_lens = [pi + ri for pi, ri in zip(p_list, r_list, strict=True)]
        if jagged_lens != expected_lens:
            raise Hy41TrainingIntegrationError(
                f"Nested log-prob jagged sequence lengths {jagged_lens} != "
                f"prompt+response lengths {expected_lens}."
            )

    min_max_r = max(r_list)
    if max_response_len is None:
        max_r = min_max_r
    else:
        if isinstance(max_response_len, bool):
            raise Hy41TrainingIntegrationError("max_response_len must be an int.")
        max_r = int(max_response_len)
        if max_r < min_max_r:
            raise Hy41TrainingIntegrationError(
                f"max_response_len={max_r} is smaller than max(response_lens)={min_max_r}."
            )

    rows: list[torch.Tensor] = []
    offset = 0
    for p_len, r_len in zip(p_list, r_list, strict=True):
        seq_end = offset + p_len + r_len
        piece = values[seq_end - r_len - 1 : seq_end - 1]
        pad_size = max_r - r_len
        rows.append(F.pad(piece, (0, pad_size)) if pad_size > 0 else piece)
        offset = seq_end
    if offset != int(values.shape[0]):
        raise Hy41TrainingIntegrationError(
            f"Packed log-prob length {values.shape[0]} does not match sum(prompt+resp)={offset}."
        )
    return torch.stack(rows, dim=0)


def compute_clipped_grpo_loss(
    *,
    actor_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio: float = 0.2,
    entropy: torch.Tensor | None = None,
    entropy_coeff: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute clipped GRPO surrogate loss in FP32 over masked response tokens."""
    if (
        isinstance(clip_ratio, bool)
        or not isinstance(clip_ratio, (int, float))
        or not math.isfinite(float(clip_ratio))
        or float(clip_ratio) <= 0.0
    ):
        raise Hy41TrainingIntegrationError(f"clip_ratio must be finite > 0, got {clip_ratio!r}.")
    if (
        isinstance(entropy_coeff, bool)
        or not isinstance(entropy_coeff, (int, float))
        or not math.isfinite(float(entropy_coeff))
    ):
        raise Hy41TrainingIntegrationError(f"entropy_coeff must be finite, got {entropy_coeff!r}.")
    if not actor_log_probs.requires_grad:
        raise Hy41TrainingIntegrationError(
            "actor_log_probs must require gradients during GRPO actor update."
        )
    if old_log_probs.requires_grad:
        raise Hy41TrainingIntegrationError(
            "old_log_probs must be detached from the old-policy forward."
        )
    expected_shape = tuple(actor_log_probs.shape)
    if (
        tuple(old_log_probs.shape) != expected_shape
        or tuple(advantages.shape) != expected_shape
        or tuple(response_mask.shape) != expected_shape
    ):
        raise Hy41TrainingIntegrationError(
            f"GRPO loss input shape mismatch: actor={expected_shape}, "
            f"old={tuple(old_log_probs.shape)}, adv={tuple(advantages.shape)}, "
            f"mask={tuple(response_mask.shape)}."
        )
    if entropy is not None and float(entropy_coeff) != 0.0:
        if tuple(entropy.shape) != expected_shape:
            raise Hy41TrainingIntegrationError(
                f"entropy shape {tuple(entropy.shape)} != actor_log_probs shape {expected_shape}."
            )

    mask = response_mask.to(dtype=torch.float32)
    if not bool(torch.isfinite(mask).all().item()) or bool((mask < 0.0).any().item()):
        raise Hy41TrainingIntegrationError("response_mask must be finite and non-negative.")
    active = mask > 0.0
    denom = mask.sum()
    denom_val = float(denom.detach().item())
    if not math.isfinite(denom_val) or denom_val <= 0.0:
        raise Hy41TrainingIntegrationError("response_mask has zero active tokens.")

    logp = actor_log_probs.float()
    old_logp = old_log_probs.detach().float()
    adv = advantages.detach().float()
    if (
        not bool(torch.isfinite(logp[active]).all().item())
        or not bool(torch.isfinite(old_logp[active]).all().item())
        or not bool(torch.isfinite(adv[active]).all().item())
    ):
        raise Hy41TrainingIntegrationError(
            "Non-finite log-probs or advantages on active response tokens."
        )

    zeros = torch.zeros_like(logp)
    neg_approx_kl = torch.where(active, logp - old_logp, zeros)
    ratio = torch.exp(torch.clamp(neg_approx_kl, min=-20.0, max=20.0))
    safe_adv = torch.where(active, adv, zeros)
    surr1 = ratio * safe_adv
    surr2 = torch.clamp(ratio, 1.0 - float(clip_ratio), 1.0 + float(clip_ratio)) * safe_adv
    pg_mat = -torch.minimum(surr1, surr2)
    pg_loss = torch.where(active, pg_mat * mask, zeros).sum() / denom

    if entropy is not None and float(entropy_coeff) != 0.0:
        ent_f = entropy.float()
        if not bool(torch.isfinite(ent_f[active]).all().item()):
            raise Hy41TrainingIntegrationError("Non-finite entropy on active response tokens.")
        ent_loss = torch.where(active, ent_f * mask, zeros).sum() / denom
        total_loss = pg_loss - float(entropy_coeff) * ent_loss
    else:
        total_loss = pg_loss

    with torch.no_grad():
        clipped = (surr2 < surr1).float()
        pg_clipfrac = float((torch.where(active, clipped * mask, zeros).sum() / denom).item())
        ppo_kl = float((torch.where(active, (old_logp - logp) * mask, zeros).sum() / denom).item())

    return total_loss, {
        "actor/total_loss": float(total_loss.detach().item()),
        "actor/pg_loss": float(pg_loss.detach().item()),
        "actor/pg_clipfrac": pg_clipfrac,
        "actor/ppo_kl": ppo_kl,
    }


def build_verl_grpo_batch(
    prompt_ids_list: Sequence[Sequence[int]],
    response_ids_list: Sequence[Sequence[int]],
    rewards: Sequence[float] | torch.Tensor,
    *,
    prompt_group_ids: Sequence[Any] | None = None,
    micro_batch_size: int | None = None,
    temperature: float = 1.0,
    response_masks: Sequence[Sequence[float]] | None = None,
    allow_zero_advantage: bool = False,
    advantage_eps: float | None = None,
    loss_cfg: GrpoLossConfig | None = None,
    device: str | torch.device = "cpu",
) -> Any:
    """Build a real ``verl`` jagged ``NO_PADDING`` ``TensorDict`` for ``MegatronLiteEngine``."""
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu
    from verl.utils.dataset.dataset_utils import DatasetPadMode

    bsz = len(prompt_ids_list)
    if bsz == 0 or len(response_ids_list) != bsz:
        raise Hy41TrainingIntegrationError(
            "prompt_ids_list and response_ids_list must have equal non-zero batch size."
        )
    if isinstance(micro_batch_size, bool):
        raise Hy41TrainingIntegrationError("micro_batch_size must be an int or None.")
    mb_size = bsz if micro_batch_size is None else int(micro_batch_size)
    if mb_size < 1 or mb_size > bsz or bsz % mb_size != 0:
        raise Hy41TrainingIntegrationError(
            f"micro_batch_size={mb_size} must evenly divide batch size {bsz}."
        )
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0.0
    ):
        raise Hy41TrainingIntegrationError(f"temperature must be finite > 0, got {temperature!r}.")
    if response_masks is not None and len(response_masks) != bsz:
        raise Hy41TrainingIntegrationError(
            f"response_masks length {len(response_masks)} != batch size {bsz}."
        )
    resolved_group_ids = (
        list(prompt_group_ids)
        if prompt_group_ids is not None
        else [tuple(int(t) for t in p) for p in prompt_ids_list]
    )
    resolved_adv_eps = (
        float(loss_cfg.advantage_eps)
        if advantage_eps is None and loss_cfg is not None
        else (1e-6 if advantage_eps is None else advantage_eps)
    )
    if (
        isinstance(resolved_adv_eps, bool)
        or not isinstance(resolved_adv_eps, (int, float))
        or not math.isfinite(float(resolved_adv_eps))
        or float(resolved_adv_eps) <= 0.0
    ):
        raise Hy41TrainingIntegrationError(
            f"advantage_eps must be finite and > 0, got {resolved_adv_eps!r}"
        )
    adv_per_seq = compute_grpo_group_advantages(
        rewards,
        group_ids=resolved_group_ids,
        eps=float(resolved_adv_eps),
        allow_zero_advantage=allow_zero_advantage,
    )
    if adv_per_seq.numel() != bsz:
        raise Hy41TrainingIntegrationError(
            f"rewards length {adv_per_seq.numel()} != batch size {bsz}."
        )

    dev = torch.device(device)
    prompts_rows: list[torch.Tensor] = []
    responses_rows: list[torch.Tensor] = []
    full_rows: list[torch.Tensor] = []
    mask_rows: list[torch.Tensor] = []
    adv_rows: list[torch.Tensor] = []

    for i in range(bsz):
        p = torch.as_tensor(prompt_ids_list[i], dtype=torch.int64, device=dev).reshape(-1)
        r = torch.as_tensor(response_ids_list[i], dtype=torch.int64, device=dev).reshape(-1)
        if p.numel() == 0 or r.numel() == 0:
            raise Hy41TrainingIntegrationError(
                f"Sample {i} has empty prompt ({p.numel()}) or response ({r.numel()})."
            )
        if response_masks is not None:
            m = torch.as_tensor(response_masks[i], dtype=torch.float32, device=dev).reshape(-1)
            if m.numel() != r.numel():
                raise Hy41TrainingIntegrationError(
                    f"response_mask length {m.numel()} != response length "
                    f"{r.numel()} at sample {i}."
                )
            if not bool(torch.isfinite(m).all().item()) or bool((m < 0.0).any().item()):
                raise Hy41TrainingIntegrationError(
                    f"response_mask at sample {i} must be finite and non-negative."
                )
        else:
            m = torch.ones(r.numel(), dtype=torch.float32, device=dev)
        prompts_rows.append(p)
        responses_rows.append(r)
        full_rows.append(torch.cat([p, r], dim=0))
        mask_rows.append(m)
        adv_rows.append(
            torch.full((r.numel(),), float(adv_per_seq[i].item()), dtype=torch.float32, device=dev)
        )

    for mb_idx, start in enumerate(range(0, bsz, mb_size)):
        mb_tok_sum = sum(float(m.sum().item()) for m in mask_rows[start : start + mb_size])
        if not math.isfinite(mb_tok_sum) or mb_tok_sum <= 0.0:
            raise Hy41TrainingIntegrationError(
                f"Microbatch {mb_idx} (rows {start}:{start + mb_size}) has zero active tokens."
            )

    max_resp_len = max(int(r.numel()) for r in responses_rows)
    padded_mask = torch.stack([F.pad(m, (0, max_resp_len - m.numel())) for m in mask_rows], dim=0)
    padded_adv = torch.stack([F.pad(a, (0, max_resp_len - a.numel())) for a in adv_rows], dim=0)

    td = TensorDict(
        {
            "input_ids": torch.nested.as_nested_tensor(full_rows, layout=torch.jagged),
            "prompts": torch.nested.as_nested_tensor(prompts_rows, layout=torch.jagged),
            "responses": torch.nested.as_nested_tensor(responses_rows, layout=torch.jagged),
            "response_mask": torch.nested.as_nested_tensor(mask_rows, layout=torch.jagged),
            "loss_mask": torch.nested.as_nested_tensor(mask_rows, layout=torch.jagged),
            "advantages": padded_adv,
            "padded_response_mask": padded_mask,
            "temperature": torch.full((bsz,), float(temperature), dtype=torch.float32, device=dev),
        },
        batch_size=[bsz],
    )
    tu.assign_non_tensor(
        td,
        pad_mode=DatasetPadMode.NO_PADDING,
        max_response_len=max_resp_len,
        global_batch_size=bsz,
        micro_batch_size=mb_size,
        micro_batch_size_per_gpu=mb_size,
        use_dynamic_bsz=False,
        max_token_len_per_gpu=sum(int(row.numel()) for row in full_rows),
        calculate_entropy=True,
    )
    return td


def _extract_model_output_logprobs(result: Mapping[str, Any], batch: Any) -> torch.Tensor:
    from verl.workers.utils.padding import no_padding_2_padding

    model_output = result.get("model_output", {})
    nested_lp = model_output.get("log_probs")
    if nested_lp is None:
        raise Hy41TrainingIntegrationError(
            "MegatronLiteEngine forward did not return model_output['log_probs']."
        )
    return no_padding_2_padding(nested_lp, batch).float()


def run_hy41_grpo_step(
    engine: Any,
    batch: Any,
    *,
    step: int = 1,
    adapter_export_dir: str | Path | None = None,
    adapter_version: int = 1,
    base_model_digest: str | None = None,
    config_fingerprint: str = "",
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    n_routed_experts: int | None = None,
    loss_cfg: GrpoLossConfig | None = None,
    recompute_old_log_probs: bool = True,
    expected_lora_targets: Iterable[str] | None = None,
    min_lora_update_delta: float = 1e-12,
) -> GrpoStepResult:
    """Execute one verified GRPO step on a real ``verl`` ``MegatronLiteEngine`` actor."""
    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.padding import no_padding_2_padding

    if not recompute_old_log_probs:
        raise Hy41TrainingIntegrationError(
            "Bypassed old-policy log-prob recomputation is forbidden; "
            "I2 requires an independent eval/forward_only old-policy pass."
        )
    if "old_log_probs" in batch.keys():
        raise Hy41TrainingIntegrationError(
            "Pre-injected batch['old_log_probs'] is refused; I2 must recompute "
            "old_log_probs via independent eval_mode forward_only pass."
        )

    cfg = loss_cfg or GrpoLossConfig()
    model = getattr(engine, "module", None)
    handle = getattr(engine, "handle", None)
    if model is None or handle is None:
        raise Hy41TrainingIntegrationError(
            "verl_mlite engine must expose initialized 'module' and 'handle' attributes."
        )
    optimizer = getattr(handle, "_optimizer", None)
    if optimizer is None:
        raise Hy41TrainingIntegrationError(
            "verl_mlite engine.handle is missing '_optimizer'; verify MegatronLiteEngine contract."
        )
    handle_extras = getattr(handle, "_extras", None)
    if handle_extras is not None and not isinstance(handle_extras, Mapping):
        raise Hy41TrainingIntegrationError(
            f"verl_mlite engine.handle._extras must be a Mapping, got {type(handle_extras)!r}."
        )
    freeze_audit = audit_frozen_base_and_engram(
        model, optimizer, expected_targets=expected_lora_targets
    )
    frozen_before = snapshot_frozen_digests(model)
    lora_before = snapshot_lora_weights(model)
    resolved_base_digest = base_model_digest or compute_base_model_digest(model)
    if not config_fingerprint and isinstance(handle_extras, Mapping):
        mcfg = handle_extras.get("model_cfg")
        if mcfg is not None and callable(getattr(mcfg, "config_fingerprint", None)):
            config_fingerprint = mcfg.config_fingerprint()

    # Phase 1: Independent old-policy forward (eval_mode, forward_only=True, no_grad).
    old_policy_capture_id = f"old_policy:{step}:{uuid.uuid4().hex[:12]}"
    with engine.eval_mode():
        if torch.is_grad_enabled():
            raise Hy41TrainingIntegrationError(
                "engine.eval_mode() left gradients enabled during old-policy forward."
            )
        old_out = engine.forward_backward_batch(batch, loss_function=None, forward_only=True)
    old_log_probs = _extract_model_output_logprobs(old_out, batch).detach().clone()
    if old_log_probs.requires_grad:
        raise Hy41TrainingIntegrationError("Recomputed old_log_probs unexpectedly requires grad.")

    # Attach freshly recomputed old_log_probs and explicit sample identities to a shallow
    # clone for the actor update pass (so microbatch order is provable on fallback).
    bsz = int(old_log_probs.shape[0])
    train_batch = batch.clone(recurse=False)
    train_batch["old_log_probs"] = old_log_probs
    train_batch["_hy41_sample_indices"] = torch.arange(
        bsz, dtype=torch.int64, device=old_log_probs.device
    )

    # Phase 2: Grad-enabled actor forward + clipped GRPO loss backward + optimizer step.
    grad_actor_capture_id = f"grad_actor:{step}:{uuid.uuid4().hex[:12]}"
    captured_actor_lp: list[tuple[list[int] | None, torch.Tensor]] = []
    captured_metrics: list[tuple[float, dict[str, float]]] = []
    captured_scaling_meta: list[tuple[float, int]] = []

    def _grpo_loss_fn(model_output: dict[str, torch.Tensor], data: Any, dp_group: Any = None):
        del dp_group
        actor_lp = no_padding_2_padding(model_output["log_probs"], data)
        if not actor_lp.requires_grad:
            raise Hy41TrainingIntegrationError(
                "Grad-enabled actor forward produced log_probs with requires_grad=False."
            )
        entropy_t = model_output.get("entropy")
        padded_ent = no_padding_2_padding(entropy_t, data) if entropy_t is not None else None
        loss, metrics = compute_clipped_grpo_loss(
            actor_log_probs=actor_lp,
            old_log_probs=data["old_log_probs"],
            advantages=data["advantages"],
            response_mask=data["padded_response_mask"],
            clip_ratio=cfg.clip_ratio,
            entropy=padded_ent,
            entropy_coeff=cfg.entropy_coeff,
        )
        tok_weight = float(data["padded_response_mask"].detach().float().sum().item())
        batch_num_tokens = tu.get_non_tensor_data(data=data, key="batch_num_tokens", default=None)
        if batch_num_tokens is None:
            raise Hy41TrainingIntegrationError(
                "Missing required 'batch_num_tokens' non-tensor metadata on microbatch; "
                "refusing silent fallback to microbatch-local token weighting."
            )
        dp_size = tu.get_non_tensor_data(data=data, key="dp_size", default=None)
        if dp_size is None:
            raise Hy41TrainingIntegrationError(
                "Missing required 'dp_size' non-tensor metadata on microbatch; "
                "refusing unverified DP loss scaling."
            )
        if (
            isinstance(batch_num_tokens, bool)
            or not isinstance(batch_num_tokens, (int, float))
            or not math.isfinite(float(batch_num_tokens))
            or float(batch_num_tokens) <= 0.0
        ):
            raise Hy41TrainingIntegrationError(
                f"Invalid batch_num_tokens={batch_num_tokens!r} during GRPO loss scaling."
            )
        if (
            isinstance(dp_size, bool)
            or not isinstance(dp_size, (int, float))
            or not math.isfinite(float(dp_size))
            or float(dp_size) < 1.0
            or not float(dp_size).is_integer()
        ):
            raise Hy41TrainingIntegrationError(
                f"Invalid dp_size={dp_size!r} during GRPO loss scaling."
            )
        bnt_f = float(batch_num_tokens)
        dp_i = int(dp_size)
        # MegatronLiteEngine._make_runtime_loss_fn multiplies by num_microbatches so
        # train_step's 1/num_microbatches cancels out and microbatch gradients sum unscaled.
        # Scale by (tok_weight / batch_num_tokens) * dp_size to match verl's global token mean
        # (Megatron-Lite's DP finalize_grads applies ReduceOp.AVG, dividing by dp_size).
        scaled_loss = loss * (tok_weight / bnt_f) * float(dp_i)

        sample_idxs: list[int] | None = None
        if "_hy41_sample_indices" in data.keys():
            raw_idx = data["_hy41_sample_indices"].detach().cpu().reshape(-1)
            if int(raw_idx.numel()) != int(actor_lp.shape[0]):
                raise Hy41TrainingIntegrationError(
                    f"Microbatch _hy41_sample_indices length {int(raw_idx.numel())} != "
                    f"actor_log_probs batch size {int(actor_lp.shape[0])}."
                )
            sample_idxs = [int(x) for x in raw_idx.tolist()]

        captured_actor_lp.append((sample_idxs, actor_lp.detach().clone()))
        captured_metrics.append((tok_weight, metrics))
        captured_scaling_meta.append((bnt_f, dp_i))
        return scaled_loss, metrics

    with engine.train_mode():
        if not torch.is_grad_enabled():
            raise Hy41TrainingIntegrationError(
                "engine.train_mode() disabled gradients during actor update."
            )
        engine.optimizer_zero_grad()
        train_out = engine.forward_backward_batch(
            train_batch, loss_function=_grpo_loss_fn, forward_only=False
        )
        grad_norm = float(engine.optimizer_step())
        if not math.isfinite(grad_norm):
            raise Hy41TrainingIntegrationError(
                f"Non-finite gradient norm ({grad_norm}) during GRPO step; "
                "refusing to advance LR scheduler or export adapter."
            )
        engine.lr_scheduler_step()

    if not captured_actor_lp:
        raise Hy41TrainingIntegrationError("GRPO loss function did not execute during actor step.")

    total_tok_weight = sum(w for w, _ in captured_metrics)
    if total_tok_weight <= 0.0:
        raise Hy41TrainingIntegrationError("Zero total active response tokens across microbatches.")

    first_bnt, first_dp = captured_scaling_meta[0]
    for mb_idx, (bnt_f, dp_i) in enumerate(captured_scaling_meta[1:], start=1):
        if not math.isclose(bnt_f, first_bnt, rel_tol=1e-6, abs_tol=1e-6) or dp_i != first_dp:
            raise Hy41TrainingIntegrationError(
                f"Inconsistent loss scaling metadata at microbatch {mb_idx}: "
                f"got (batch_num_tokens={bnt_f}, dp_size={dp_i}) vs "
                f"microbatch 0 ({first_bnt}, {first_dp})."
            )
    if first_dp == 1 and not math.isclose(total_tok_weight, first_bnt, rel_tol=1e-5, abs_tol=1e-5):
        raise Hy41TrainingIntegrationError(
            f"Global batch_num_tokens={first_bnt} does not match summed local active "
            f"response tokens={total_tok_weight} under dp_size=1."
        )
    if first_dp > 1 and first_bnt < total_tok_weight - 1e-5:
        raise Hy41TrainingIntegrationError(
            f"Global batch_num_tokens={first_bnt} is smaller than local active "
            f"response tokens={total_tok_weight} under dp_size={first_dp}."
        )

    # Use engine's postprocessed full-batch log-probs (already reordered across microbatches);
    # fall back to concatenating captured microbatches ONLY when canonical sample order is proven.
    if (
        isinstance(train_out, Mapping)
        and isinstance(train_out.get("model_output"), Mapping)
        and train_out["model_output"].get("log_probs") is not None
    ):
        actor_log_probs = _extract_model_output_logprobs(train_out, train_batch).detach().clone()
    else:
        if bool(tu.get_non_tensor_data(data=train_batch, key="use_dynamic_bsz", default=False)):
            raise Hy41TrainingIntegrationError(
                "Cannot reconstruct actor_log_probs from microbatch capture order when "
                "use_dynamic_bsz=True and engine omitted model_output['log_probs']."
            )
        if any(idxs is None for idxs, _ in captured_actor_lp):
            raise Hy41TrainingIntegrationError(
                "Cannot verify sample order in microbatch fallback: '_hy41_sample_indices' "
                "was not preserved on every microbatch."
            )
        observed_order = [idx for idxs, _ in captured_actor_lp if idxs is not None for idx in idxs]
        expected_order = list(range(bsz))
        if observed_order != expected_order:
            raise Hy41TrainingIntegrationError(
                "Cannot concatenate fallback microbatch actor_log_probs: observed sample "
                f"order {observed_order} != canonical order {expected_order}."
            )
        target_w = int(old_log_probs.shape[1])
        padded_chunks = [
            F.pad(lp.float(), (0, target_w - lp.shape[1])) if lp.shape[1] < target_w else lp.float()
            for _, lp in captured_actor_lp
        ]
        actor_log_probs = torch.cat(padded_chunks, dim=0)

    if tuple(actor_log_probs.shape) != tuple(old_log_probs.shape):
        raise Hy41TrainingIntegrationError(
            f"Multi-microbatch actor_log_probs shape {tuple(actor_log_probs.shape)} != "
            f"old_log_probs shape {tuple(old_log_probs.shape)}."
        )

    agg_loss = (
        sum(w * m.get("actor/total_loss", m["actor/pg_loss"]) for w, m in captured_metrics)
        / total_tok_weight
    )
    agg_clipfrac = sum(w * m["actor/pg_clipfrac"] for w, m in captured_metrics) / total_tok_weight
    agg_ppo_kl = sum(w * m["actor/ppo_kl"] for w, m in captured_metrics) / total_tok_weight

    # Phase 3: Post-step invariant verification (frozen base/Engram + effective LoRA update).
    verify_frozen_weights_unchanged(model, frozen_before)
    per_tensor_deltas = verify_effective_lora_update(
        model, lora_before, min_max_abs_delta=min_lora_update_delta
    )
    lora_max_abs_delta = max(per_tensor_deltas.values())

    mask_f = batch["padded_response_mask"].detach().float().to(actor_log_probs.device)
    old_lp_dev = old_log_probs.to(actor_log_probs.device)
    diff_masked = float(
        torch.where(
            mask_f > 0.0,
            (actor_log_probs - old_lp_dev).abs(),
            torch.zeros_like(actor_log_probs),
        )
        .max()
        .item()
    )
    if not math.isfinite(diff_masked):
        raise Hy41TrainingIntegrationError("Non-finite old_vs_actor_max_abs_diff detected.")

    manifest: AdapterManifest | None = None
    if adapter_export_dir is not None:
        manifest = export_unmerged_lora_adapter(
            model,
            adapter_export_dir,
            adapter_version=adapter_version,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            base_model_digest=resolved_base_digest,
            config_fingerprint=config_fingerprint,
            global_step=step,
            n_routed_experts=n_routed_experts,
            model_config=engine.handle._extras.get("model_cfg"),
        )

    return GrpoStepResult(
        step=int(step),
        loss=float(agg_loss),
        grad_norm=grad_norm,
        pg_clipfrac=float(agg_clipfrac),
        ppo_kl=float(agg_ppo_kl),
        old_log_probs=old_log_probs.cpu(),
        actor_log_probs=actor_log_probs.cpu(),
        response_mask=mask_f.cpu(),
        old_vs_actor_max_abs_diff=float(diff_masked),
        lora_max_abs_delta=float(lora_max_abs_delta),
        per_tensor_deltas=per_tensor_deltas,
        freeze_audit=freeze_audit,
        adapter_manifest=manifest,
        old_policy_capture_id=old_policy_capture_id,
        grad_actor_capture_id=grad_actor_capture_id,
    )


__all__ = [
    "CONTRACT",
    "GrpoLossConfig",
    "GrpoStepResult",
    "build_verl_grpo_batch",
    "compute_clipped_grpo_loss",
    "compute_grpo_group_advantages",
    "run_hy41_grpo_step",
    "slice_nested_response_logprobs",
]
