# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 Miles adapter-only weight-sync auditor (RFC #924 item 41).

Ownership invariant:
  Miles remains the sole owner of scheduling, weight-update sessions
  (`miles/backends/training_utils/weight_update/session.py`), and SGLang RPC
  transport (`miles/backends/sglang_utils/sglang_api_client.py`).
  This module provides non-intrusive pre-send (trainer) and post-receive
  (rollout) audit hooks backed by single-pass GPU checksum/delta CUDA kernels:
    1. Rejects any non-adapter / base-weight key in an adapter-only sync manifest.
    2. Verifies frozen MXFP4/BF16 base weights remain 0-bit unchanged.
    3. Validates 896-expert EP shard/rank completeness (zero gaps/overlaps) and
       exact trainer-to-rollout bitwise shard checksum agreement.
    4. Enforces monotonic policy_version and non-zero post-update refresh after
       every real optimizer step (detecting stale replay, partial EP lag, or
       1-bit wire corruption fail-closed).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Any

import torch

MILES_WEIGHT_SYNC_AUDIT_SCHEMA_VERSION = "rlkernel.k31.miles_weight_sync_audit.v1"
K31_NUM_ROUTED_EXPERTS = 896

# Allowed adapter parameter key suffixes in Miles Kimi-K3.1 W4A16 LoRA sync
ALLOWED_ADAPTER_KEY_MARKERS = (
    ".lora_a.",
    ".lora_b.",
    ".lora_A.",
    ".lora_B.",
    "lora_a_weight",
    "lora_b_weight",
    "adapter_weights",
)

FORBIDDEN_BASE_KEY_MARKERS = (
    "weight_packed",
    "weight_scale",
    "mxfp4",
    "embed_tokens.weight",
    "lm_head.weight",
)


class MilesWeightSyncAuditError(ValueError):
    """Fail-closed exception raised on any Miles adapter-only weight-sync violation."""


def _to_i64(val: int) -> int:
    u = int(val) & 0xFFFFFFFFFFFFFFFF
    return u if u < (1 << 63) else u - (1 << 64)


def _to_u64(val: int) -> int:
    return int(val) & 0xFFFFFFFFFFFFFFFF


def _bits_to_f32(bits: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0])


def _load_c_ext():
    from rl_engine import _C

    return _C


def has_cuda_kernels() -> bool:
    try:
        ext = _load_c_ext()
        return (
            torch.cuda.is_available()
            and hasattr(ext, "k31_miles_adapter_shard_audit")
            and hasattr(ext, "k31_miles_base_weight_freeze_guard")
        )
    except Exception:
        return False


def is_allowed_k31_adapter_key(param_name: str) -> bool:
    """Return True iff param_name is strictly a LoRA adapter tensor (never a base weight)."""
    if not param_name or not isinstance(param_name, str):
        return False
    lower = param_name.lower()
    if any(bad in lower for bad in FORBIDDEN_BASE_KEY_MARKERS):
        return False
    return any(marker.lower() in lower for marker in ALLOWED_ADAPTER_KEY_MARKERS)


@dataclass(frozen=True)
class AdapterShardTelemetry:
    """Single-pass GPU telemetry for one streamed adapter shard or frozen base tensor."""

    digest_u64: int
    non_finite_count: int
    changed_elements: int
    max_abs_delta: float
    l2_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "digest_hex": f"0x{self.digest_u64:016x}",
            "non_finite_count": self.non_finite_count,
            "changed_elements": self.changed_elements,
            "max_abs_delta": self.max_abs_delta,
            "l2_delta": self.l2_delta,
        }


def audit_adapter_shard_ref(
    cur_shard: torch.Tensor,
    prev_shard: torch.Tensor | None = None,
    salt: int = 0,
) -> AdapterShardTelemetry:
    """Reference telemetry. CPU SHA256-64 and GPU digests are separate profiles."""
    import hashlib

    cur = cur_shard.detach().contiguous()
    if cur.dtype in (torch.bfloat16, torch.float16, torch.float32):
        nf = int((~torch.isfinite(cur.float())).sum().item())
    else:
        nf = 0

    raw = cur.cpu().view(torch.uint8).numpy().tobytes()
    h = hashlib.sha256(_to_u64(salt).to_bytes(8, "little") + raw).digest()
    digest_u64 = int.from_bytes(h[:8], "little")

    if prev_shard is None:
        return AdapterShardTelemetry(digest_u64, nf, 0, 0.0, 0.0)

    prev = prev_shard.detach().contiguous()
    if cur.shape != prev.shape or cur.dtype != prev.dtype:
        raise MilesWeightSyncAuditError("cur_shard and prev_shard shape/dtype mismatch")

    if cur.dtype == torch.bfloat16:
        diff_mask = cur.view(torch.uint16) != prev.view(torch.uint16)
    elif cur.dtype == torch.float32:
        diff_mask = cur.view(torch.int32) != prev.view(torch.int32)
    else:
        diff_mask = cur != prev

    chg = int(diff_mask.sum().item())
    if chg == 0:
        return AdapterShardTelemetry(digest_u64, nf, 0, 0.0, 0.0)

    delta = (cur.float() - prev.float()).abs()
    max_abs = float(delta[diff_mask].max().item())
    l2 = math.sqrt(float((delta[diff_mask] * delta[diff_mask]).sum().item()))
    return AdapterShardTelemetry(digest_u64, nf, chg, max_abs, l2)


def audit_adapter_shard(
    cur_shard: torch.Tensor,
    prev_shard: torch.Tensor | None = None,
    salt: int = 0,
    *,
    use_cuda_kernel: bool = True,
) -> AdapterShardTelemetry:
    """Run single-pass GPU checksum + delta + non-finite audit on an adapter shard."""
    if use_cuda_kernel and cur_shard.is_cuda and has_cuda_kernels():
        ext = _load_c_ext()
        prev_arg = prev_shard.contiguous() if prev_shard is not None else None
        stats = ext.k31_miles_adapter_shard_audit(cur_shard.contiguous(), prev_arg, _to_i64(salt))
        vals = stats.cpu().tolist()
        sum_sq = _bits_to_f32(vals[4])
        return AdapterShardTelemetry(
            digest_u64=_to_u64(vals[0]),
            non_finite_count=int(vals[1]),
            changed_elements=int(vals[2]),
            max_abs_delta=_bits_to_f32(vals[3]),
            l2_delta=math.sqrt(max(sum_sq, 0.0)),
        )
    return audit_adapter_shard_ref(cur_shard, prev_shard, salt)


def freeze_guard_base_weight(
    base_weight: torch.Tensor,
    salt: int = 0,
    *,
    use_cuda_kernel: bool = True,
) -> tuple[int, int]:
    """Compute (digest_u64, non_finite_count) for a frozen MXFP4/BF16 base weight tensor."""
    if use_cuda_kernel and base_weight.is_cuda and has_cuda_kernels():
        ext = _load_c_ext()
        stats = ext.k31_miles_base_weight_freeze_guard(base_weight.contiguous(), _to_i64(salt))
        vals = stats.cpu().tolist()
        return _to_u64(vals[0]), int(vals[1])
    t = audit_adapter_shard_ref(base_weight, None, salt)
    return t.digest_u64, t.non_finite_count


# ---------------------------------------------------------------------------
# Miles Non-Intrusive Weight Sync Session Auditor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpertShardReceipt:
    """Per-EP-rank checksum and refresh receipt attached to a Miles sync event."""

    policy_version: int
    optimizer_step: int
    ep_rank: int
    ep_world: int
    expert_start: int
    expert_end: int
    param_name: str
    telemetry: AdapterShardTelemetry

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "optimizer_step": self.optimizer_step,
            "ep_rank": self.ep_rank,
            "ep_world": self.ep_world,
            "expert_range": [self.expert_start, self.expert_end],
            "param_name": self.param_name,
            "telemetry": self.telemetry.to_dict(),
        }


@dataclass
class MilesK31WeightSyncAuditor:
    """Read-only / fail-closed auditor observing Miles adapter-only weight sync.

    Miles owns scheduling, Ray RPC, and SGLang update_weights_from_tensor;
    this auditor verifies every streamed adapter slice and frozen base guard.
    """

    ep_world: int = 32
    num_experts: int = K31_NUM_ROUTED_EXPERTS
    strict: bool = True
    _base_fingerprints: dict[str, int] = field(default_factory=dict)
    _trainer_receipts: dict[tuple[int, str, int], ExpertShardReceipt] = field(default_factory=dict)
    _rollout_policy_version: int = -1
    _last_rollout_ep_versions: dict[tuple[str, int], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ep_world < 1 or self.num_experts % self.ep_world != 0:
            raise MilesWeightSyncAuditError(
                f"num_experts={self.num_experts} not divisible by ep_world={self.ep_world}"
            )

    def _shard_salt(
        self,
        policy_version: int,
        ep_rank: int,
        expert_start: int,
        expert_end: int,
        param_name: str,
    ) -> int:
        name_hash = 0
        for ch in param_name:
            name_hash = ((name_hash * 131) + ord(ch)) & 0xFFFFFFFF
        return (
            ((policy_version & 0xFFFF) << 48)
            | ((ep_rank & 0xFF) << 40)
            | ((expert_start & 0xFFF) << 28)
            | ((expert_end & 0xFFF) << 16)
            | (name_hash & 0xFFFF)
        )

    def register_frozen_base_weight(self, name: str, tensor: torch.Tensor) -> int:
        """Snapshot frozen MXFP4/BF16 base weight before RL updates begin."""
        digest, nf = freeze_guard_base_weight(tensor, salt=self._shard_salt(0, 0, 0, 0, name))
        if self.strict and nf > 0:
            raise MilesWeightSyncAuditError(
                f"frozen base weight {name!r} contains {nf} non-finite values"
            )
        self._base_fingerprints[name] = digest
        return digest

    def verify_frozen_base_weight(self, name: str, tensor: torch.Tensor) -> bool:
        """Prove base weight remained 0-bit unchanged across adapter-only sync cycles."""
        if name not in self._base_fingerprints:
            raise MilesWeightSyncAuditError(f"base weight {name!r} was never registered")
        digest, nf = freeze_guard_base_weight(tensor, salt=self._shard_salt(0, 0, 0, 0, name))
        if nf > 0 or digest != self._base_fingerprints[name]:
            if self.strict:
                exp_hex = f"0x{self._base_fingerprints[name]:016x}"
                raise MilesWeightSyncAuditError(
                    f"frozen base weight {name!r} mutated "
                    f"(expected {exp_hex}, got 0x{digest:016x}, non_finite={nf})"
                )
            return False
        return True

    def audit_trainer_pre_send(
        self,
        *,
        policy_version: int,
        optimizer_step: int,
        ep_rank: int,
        param_name: str,
        cur_shard: torch.Tensor,
        prev_shard: torch.Tensor | None = None,
        expect_update_delta: bool = False,
    ) -> ExpertShardReceipt:
        """Audit one adapter slice on the Miles Megatron trainer before streaming."""
        if not is_allowed_k31_adapter_key(param_name):
            raise MilesWeightSyncAuditError(
                f"adapter-only sync rejected non-adapter parameter {param_name!r}"
            )
        if ep_rank < 0 or ep_rank >= self.ep_world:
            raise MilesWeightSyncAuditError(f"ep_rank={ep_rank} out of range [0, {self.ep_world})")

        per = self.num_experts // self.ep_world
        e_lo, e_hi = ep_rank * per, (ep_rank + 1) * per
        salt = self._shard_salt(policy_version, ep_rank, e_lo, e_hi, param_name)
        tel = audit_adapter_shard(cur_shard, prev_shard, salt=salt)

        if self.strict and tel.non_finite_count > 0:
            raise MilesWeightSyncAuditError(
                f"trainer adapter {param_name!r} ep_rank={ep_rank} has "
                f"{tel.non_finite_count} NaN/Inf"
            )
        if (
            self.strict
            and expect_update_delta
            and prev_shard is not None
            and tel.changed_elements == 0
        ):
            raise MilesWeightSyncAuditError(
                f"policy_version={policy_version} expected post-update delta on {param_name!r} "
                f"ep_rank={ep_rank}, but 0 elements changed (stale adapter)"
            )

        receipt = ExpertShardReceipt(
            policy_version=policy_version,
            optimizer_step=optimizer_step,
            ep_rank=ep_rank,
            ep_world=self.ep_world,
            expert_start=e_lo,
            expert_end=e_hi,
            param_name=param_name,
            telemetry=tel,
        )
        self.register_trainer_receipt(receipt)
        return receipt

    def register_trainer_receipt(self, receipt: ExpertShardReceipt) -> None:
        """Register a receipt transported alongside its shard by the Miles caller."""
        per = self.num_experts // self.ep_world
        if (
            not is_allowed_k31_adapter_key(receipt.param_name)
            or receipt.ep_world != self.ep_world
            or not 0 <= receipt.ep_rank < self.ep_world
            or receipt.expert_start != receipt.ep_rank * per
            or receipt.expert_end != (receipt.ep_rank + 1) * per
            or (self.strict and receipt.telemetry.non_finite_count != 0)
        ):
            raise MilesWeightSyncAuditError("invalid trainer receipt")
        key = (receipt.policy_version, receipt.param_name, receipt.ep_rank)
        if key in self._trainer_receipts and self._trainer_receipts[key] != receipt:
            raise MilesWeightSyncAuditError("conflicting trainer receipt")
        self._trainer_receipts[key] = receipt

    def audit_rollout_post_receive(
        self,
        *,
        policy_version: int,
        ep_rank: int,
        param_name: str,
        received_shard: torch.Tensor,
        prev_rollout_shard: torch.Tensor | None = None,
    ) -> ExpertShardReceipt:
        """Verify received adapter shard on Miles SGLang rollout matches trainer checksum."""
        if not is_allowed_k31_adapter_key(param_name):
            raise MilesWeightSyncAuditError(
                f"rollout rejected non-adapter parameter {param_name!r}"
            )
        key = (policy_version, param_name, ep_rank)
        if key not in self._trainer_receipts:
            raise MilesWeightSyncAuditError(
                f"no trainer pre-send receipt for policy_version={policy_version}, "
                f"param={param_name!r}, ep_rank={ep_rank}"
            )
        expected = self._trainer_receipts[key]
        prev_ver = self._last_rollout_ep_versions.get((param_name, ep_rank), -1)
        if policy_version < prev_ver:
            raise MilesWeightSyncAuditError(
                f"stale policy_version regression: received v{policy_version} < v{prev_ver}"
            )

        salt = self._shard_salt(
            policy_version, ep_rank, expected.expert_start, expected.expert_end, param_name
        )
        tel = audit_adapter_shard(received_shard, prev_rollout_shard, salt=salt)
        if tel.non_finite_count > 0:
            raise MilesWeightSyncAuditError(
                f"rollout received {tel.non_finite_count} non-finite elements on {param_name!r}"
            )
        if tel.digest_u64 != expected.telemetry.digest_u64:
            raise MilesWeightSyncAuditError(
                f"wire checksum mismatch on {param_name!r} ep_rank={ep_rank} v{policy_version}: "
                f"trainer=0x{expected.telemetry.digest_u64:016x} vs rollout=0x{tel.digest_u64:016x}"
            )

        self._last_rollout_ep_versions[(param_name, ep_rank)] = policy_version
        return ExpertShardReceipt(
            policy_version=policy_version,
            optimizer_step=expected.optimizer_step,
            ep_rank=ep_rank,
            ep_world=self.ep_world,
            expert_start=expected.expert_start,
            expert_end=expected.expert_end,
            param_name=param_name,
            telemetry=tel,
        )

    def verify_complete_ep_refresh(self, *, policy_version: int, param_name: str) -> dict[str, Any]:
        """Prove ALL EP ranks 0..ep_world-1 refreshed to exact policy_version (no partial lag)."""
        lagging: list[int] = []
        covered_experts = 0
        per = self.num_experts // self.ep_world
        for r in range(self.ep_world):
            v = self._last_rollout_ep_versions.get((param_name, r), -1)
            if v != policy_version:
                lagging.append(r)
            else:
                covered_experts += per
        if lagging and self.strict:
            raise MilesWeightSyncAuditError(
                f"partial EP shard lag on {param_name!r} v{policy_version}: "
                f"{len(lagging)}/{self.ep_world} ranks stale ({lagging[:8]})"
            )
        self._rollout_policy_version = policy_version
        return {
            "policy_version": policy_version,
            "param_name": param_name,
            "ep_world": self.ep_world,
            "covered_experts": covered_experts,
            "lagging_ranks": lagging,
            "complete": len(lagging) == 0 and covered_experts == self.num_experts,
        }


__all__ = [
    "ALLOWED_ADAPTER_KEY_MARKERS",
    "AdapterShardTelemetry",
    "ExpertShardReceipt",
    "FORBIDDEN_BASE_KEY_MARKERS",
    "K31_NUM_ROUTED_EXPERTS",
    "MILES_WEIGHT_SYNC_AUDIT_SCHEMA_VERSION",
    "MilesK31WeightSyncAuditor",
    "MilesWeightSyncAuditError",
    "audit_adapter_shard",
    "audit_adapter_shard_ref",
    "freeze_guard_base_weight",
    "has_cuda_kernels",
    "is_allowed_k31_adapter_key",
]
