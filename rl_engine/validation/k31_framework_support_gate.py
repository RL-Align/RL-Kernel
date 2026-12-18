# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 framework support gate (RFC #924 item 02).

Records the audited snapshot of Miles, verl, and Vime support across model definition,
training, rollout, weight sync, multi-node orchestration, and LoRA by source
tier (`main` vs `pr` / `draft_pr` vs `custom_image`) and selects the primary
reproducible CUDA revision (`radixark/miles` PR #4667 stacked on PR #4666)
plus secondary ROCm comparator (`verl-project/verl` draft PR #8574).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Any

FRAMEWORK_SUPPORT_GATE_SCHEMA_VERSION = "rlkernel.k31.framework_support_gate.v1"

SUPPORT_TIERS = frozenset({"main", "pr", "draft_pr", "custom_image", "unsupported"})
VALID_ROLES = frozenset({"primary_cuda", "secondary_rocm_comparator", "future_gate"})
CAPABILITY_AXES = (
    "model",
    "training",
    "rollout",
    "weight_sync",
    "multi_node",
    "lora",
)


class FrameworkSupportGateError(ValueError):
    """Fail-closed exception for invalid or non-reproducible framework gate entries."""


@dataclass(frozen=True)
class FrameworkRevisionRecord:
    """Pinned reproducible revision record for one RL framework."""

    framework: str
    repo: str
    role: str
    backend: str
    main_head_sha: str
    main_head_date: str
    pinned_ref: str
    pinned_pr_numbers: tuple[int, ...]
    pinned_head_sha: str
    merged_to_main: bool
    is_draft_pr: bool
    capabilities: Mapping[str, str]
    key_evidence_files: tuple[str, ...]
    notes: str
    snapshot_date: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "capabilities", MappingProxyType(dict(self.capabilities)))
        if self.role not in VALID_ROLES:
            raise FrameworkSupportGateError(f"invalid role {self.role!r}")
        if set(self.capabilities.keys()) != set(CAPABILITY_AXES):
            raise FrameworkSupportGateError(
                f"capabilities must cover exact axes {CAPABILITY_AXES}, got {self.capabilities}"
            )
        for axis, tier in self.capabilities.items():
            if tier not in SUPPORT_TIERS:
                raise FrameworkSupportGateError(
                    f"invalid support tier {tier!r} on {self.framework}.{axis}"
                )
        if self.role != "future_gate":
            for sha in (self.main_head_sha, self.pinned_head_sha):
                if not re.fullmatch(r"[0-9a-fA-F]{40}", sha):
                    raise FrameworkSupportGateError(f"{self.role} must pin a full 40-char hex SHA")
        if self.role == "primary_cuda":
            if self.is_draft_pr or "draft_pr" in self.capabilities.values():
                raise FrameworkSupportGateError("primary_cuda cannot select an unready draft PR")
            if any(tier == "unsupported" for tier in self.capabilities.values()):
                raise FrameworkSupportGateError("primary_cuda must cover all 6 capability axes")

    @property
    def readiness_score(self) -> float:
        weights = {
            "main": 1.0,
            "pr": 0.85,
            "custom_image": 0.70,
            "draft_pr": 0.55,
            "unsupported": 0.0,
        }
        return sum(weights[self.capabilities[a]] for a in CAPABILITY_AXES) / len(CAPABILITY_AXES)

    def to_dict(self) -> dict[str, Any]:
        return {
            "framework": self.framework,
            "snapshot_date": self.snapshot_date,
            "repo": self.repo,
            "role": self.role,
            "backend": self.backend,
            "main_head_sha": self.main_head_sha,
            "main_head_date": self.main_head_date,
            "pinned_ref": self.pinned_ref,
            "pinned_pr_numbers": list(self.pinned_pr_numbers),
            "pinned_head_sha": self.pinned_head_sha,
            "merged_to_main": self.merged_to_main,
            "is_draft_pr": self.is_draft_pr,
            "capabilities": dict(self.capabilities),
            "readiness_score": round(self.readiness_score, 4),
            "key_evidence_files": list(self.key_evidence_files),
            "notes": self.notes,
        }


# Snapshot audited 2026-12-07 via GitHub API against radixark/miles & verl-project/verl
K31_FRAMEWORK_RECORDS: tuple[FrameworkRevisionRecord, ...] = (
    FrameworkRevisionRecord(
        snapshot_date="2026-12-07",
        framework="miles",
        repo="radixark/miles",
        role="primary_cuda",
        backend="CUDA (32xH200 / 16xB300, Megatron + SGLang)",
        main_head_sha="1cc8b8818a040b1fb19e1614d5a637ea9a77876c",
        main_head_date="2026-12-06T07:35:33Z",
        pinned_ref="PR #4667 (stacked on PR #4666 / jiajun/kimi-k31-model-support)",
        pinned_pr_numbers=(4666, 4667),
        pinned_head_sha="e48b55133a96758c4c3de47a21c4aa14882faa47",
        merged_to_main=False,
        is_draft_pr=False,
        capabilities={
            "model": "pr",
            "training": "pr",
            "rollout": "pr",
            "weight_sync": "pr",
            "multi_node": "pr",
            "lora": "pr",
        },
        key_evidence_files=(
            "miles_plugins/mbridge/kimi_k31.py",
            "miles/kernels/attention/dsa/indexer.py",
            "miles/kernels/attention/dsa/sparse_attention.py",
            "miles/backends/megatron_utils/lora/native/spec/moe.py",
            "miles/backends/training_utils/weight_update/session.py",
            "miles/backends/sglang_utils/sglang_api_client.py",
            "scripts/kimi_k31_w4a16_lora_common.py",
        ),
        notes=(
            "Primary CUDA reproducible revision: PR #4666 (164fafb77c) adds Kimi-K3.1 DSA "
            "indexer & mbridge; PR #4667 (e48b55133a) adds W4A16 LoRA RL, MXFP4 experts, "
            "adapter-only weight sync, and 32xH200/16xB300 recipes. Neither PR is merged "
            "into main yet."
        ),
    ),
    FrameworkRevisionRecord(
        snapshot_date="2026-12-07",
        framework="verl",
        repo="verl-project/verl",
        role="secondary_rocm_comparator",
        backend="ROCm (2x8 MI355X, Megatron mLite + vLLM ROCm)",
        main_head_sha="acaee214fc1a9af4802718effb02e6995a30dfab",
        main_head_date="2026-12-04T13:47:26Z",
        pinned_ref="Draft PR #8574 + custom ROCm Dockerfile",
        pinned_pr_numbers=(8574,),
        pinned_head_sha="d070603b11e0727603707571ef021ffdb40c1277",
        merged_to_main=False,
        is_draft_pr=True,
        capabilities={
            "model": "draft_pr",
            "training": "draft_pr",
            "rollout": "custom_image",
            "weight_sync": "draft_pr",
            "multi_node": "draft_pr",
            "lora": "draft_pr",
        },
        key_evidence_files=(
            "docker/rocm/Dockerfile.rocm.kimi-k31.true-on-policy",
            "examples/grpo_trainer/run_kimi_k3_1_megatron_lite.sh",
            "tests/workers/test_lora_expert_slice_kwargs_on_cpu.py",
            "verl/third_party/vllm/__init__.py",
        ),
        notes=(
            "Secondary ROCm comparator only (draft PR #8574, not merged into main). "
            "Requires custom ROCm container image for MI355X true on-policy GRPO with "
            "per-rank expert LoRA slice sync."
        ),
    ),
    FrameworkRevisionRecord(
        snapshot_date="2026-12-07",
        framework="vime",
        repo="RL-Align/vime",
        role="future_gate",
        backend="CUDA + ROCm (deferred to G5 / item 45)",
        main_head_sha="unpinned-no-k31-provider",
        main_head_date="2026-12-07T00:00:00Z",
        pinned_ref="none (missing Kimi-K3.1 provider/converter)",
        pinned_pr_numbers=(),
        pinned_head_sha="",
        merged_to_main=False,
        is_draft_pr=False,
        capabilities={
            "model": "unsupported",
            "training": "unsupported",
            "rollout": "unsupported",
            "weight_sync": "unsupported",
            "multi_node": "unsupported",
            "lora": "unsupported",
        },
        key_evidence_files=(
            "rl_engine/integrations/orchestrators/vime/providers/attention.py",
            "rl_engine/integrations/orchestrators/vime/providers/logp.py",
        ),
        notes=(
            "No Kimi-K3.1 model provider, HF<->Megatron converter, KDA/DSA/MXFP4/AttnRes "
            "recipe, or routed-expert LoRA sync exists. Must not claim a Vime baseline "
            "until independent full train+rollout smoke (G5 / item 45)."
        ),
    ),
)


def select_primary_cuda_framework(
    records: tuple[FrameworkRevisionRecord, ...] = K31_FRAMEWORK_RECORDS,
) -> FrameworkRevisionRecord:
    """Fail-closed selector returning the unique reproducible primary CUDA framework."""
    primaries = [r for r in records if r.role == "primary_cuda"]
    if len(primaries) != 1:
        raise FrameworkSupportGateError(
            f"expected exactly 1 primary_cuda record, found {len(primaries)}"
        )
    chosen = primaries[0]
    if chosen.is_draft_pr or not re.fullmatch(r"[0-9a-fA-F]{40}", chosen.pinned_head_sha):
        raise FrameworkSupportGateError("primary_cuda must pin a non-draft 40-char revision")
    return chosen


def validate_framework_support_gate(
    records: tuple[FrameworkRevisionRecord, ...] = K31_FRAMEWORK_RECORDS,
) -> dict[str, Any]:
    """Validate a dated snapshot offline. PR status reflects the audit date only."""
    by_name = {r.framework: r for r in records}
    if len(by_name) != len(records):
        raise FrameworkSupportGateError("duplicate framework name")
    for required in ("miles", "verl", "vime"):
        if required not in by_name:
            raise FrameworkSupportGateError(f"missing required framework {required!r}")

    primary = select_primary_cuda_framework(records)
    verl = by_name["verl"]
    vime = by_name["vime"]
    if primary.framework != "miles" or primary.merged_to_main:
        raise FrameworkSupportGateError("Miles must be the unmerged primary CUDA selection")
    if verl.role != "secondary_rocm_comparator" or not verl.is_draft_pr:
        raise FrameworkSupportGateError("verl must be the draft ROCm comparator")
    if vime.role != "future_gate":
        raise FrameworkSupportGateError("vime must retain its future gate role")
    if verl.merged_to_main:
        raise FrameworkSupportGateError("verl #8574 must not be falsely marked merged_to_main")
    if any(t != "unsupported" for t in vime.capabilities.values()):
        raise FrameworkSupportGateError("vime must remain unsupported until G5 smoke evidence")

    snapshot = primary.snapshot_date
    if not snapshot or any(r.snapshot_date != snapshot for r in records):
        raise FrameworkSupportGateError("records must share one snapshot date")
    try:
        if date.fromisoformat(snapshot).isoformat() != snapshot:
            raise ValueError
    except ValueError as exc:
        raise FrameworkSupportGateError("invalid snapshot date, expected YYYY-MM-DD") from exc

    return {
        "snapshot_date": snapshot,
        "schema_version": FRAMEWORK_SUPPORT_GATE_SCHEMA_VERSION,
        "primary_cuda_framework": primary.framework,
        "primary_cuda_sha": primary.pinned_head_sha,
        "primary_cuda_prs": list(primary.pinned_pr_numbers),
        "secondary_rocm_framework": verl.framework,
        "secondary_rocm_sha": verl.pinned_head_sha,
        "records": [r.to_dict() for r in records],
    }


__all__ = [
    "CAPABILITY_AXES",
    "FRAMEWORK_SUPPORT_GATE_SCHEMA_VERSION",
    "FrameworkRevisionRecord",
    "FrameworkSupportGateError",
    "K31_FRAMEWORK_RECORDS",
    "SUPPORT_TIERS",
    "VALID_ROLES",
    "select_primary_cuda_framework",
    "validate_framework_support_gate",
]
