# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 Vime future gate (RFC #924 item 45).

Vime (``RL-Align/vime``) has no Kimi-K3.1 model provider, HF<->Megatron converter, KDA / Gated
DSA / AttnRes / SiTU-GLU / latent-MoE / MXFP4 / routed-expert-LoRA / MoonViT support, and its
pinned rollout engine does not know the K3.1 architecture.  This module records those gaps as a
typed requirement list with machine-collectable evidence (repo, SHA, ``path:line`` or "absent:
searched patterns ... in tree SHA ..."), names the PR that would close each one (Vime side or
RL-Kernel side, with RFC item and PR number when one exists), and defines the strict schema of
the future independent full train+rollout smoke.

The gate is fail-closed.  :func:`evaluate_vime_gate` returns ``BLOCKED`` until a smoke artifact
passes :func:`validate_smoke_artifact`, and :func:`assert_vime_baseline_claim_allowed` refuses any
"Vime baseline" claim otherwise.  The gate cross-checks the item-02 framework support gate
(``k31_framework_support_gate``): Vime must stay ``unsupported`` on every axis until a valid smoke
artifact exists.  Nothing here imports or executes Vime code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from rl_engine.validation.k31_framework_support_gate import (
    CAPABILITY_AXES,
    K31_FRAMEWORK_RECORDS,
    FrameworkRevisionRecord,
)

VIME_FUTURE_GATE_SCHEMA_VERSION = "rlkernel.k31.vime_future_gate.v1"
VIME_SMOKE_SCHEMA_VERSION = "rlkernel.k31.vime_smoke.v1"

GATE_BLOCKED = "BLOCKED"
GATE_SMOKE_VALIDATED = "SMOKE_VALIDATED"

AUDIT_DATE = "2026-12-07"

# ----------------------------------------------------------------------------------------------
# Audited revisions.  Every SHA below was resolved against the public repository on AUDIT_DATE.
# ----------------------------------------------------------------------------------------------
VIME_REPO = "RL-Align/vime"
VIME_MAIN_SHA = "b9ecdf5d6b359e9421aabc9a90ffb6bb666f6716"  # main HEAD, 2026-08-28
VIME_MAIN_TREE_SHA = "2479a14af4db3717e47a88638f397cbe4ba0217e"
# Pinned by examples/vime_qwen3_8b_tp4_cp2_200/companion_patches/sources.json.  Its tree is
# identical to the main HEAD tree (main HEAD is a merge commit on top of the base).
VIME_COMPANION_BASE_SHA = "c80200e7aef08edc918e50a3998ea981bd689934"
# Not fetchable from GitHub (``not our ref``); only the RL-Kernel patch that recreates it exists.
VIME_COMPANION_TESTED_SHA = "4a25438f5172aa75a076a51574a0564937757aa1"

RLK_REPO = "RL-Align/RL-Kernel"
RLK_AUDIT_SHA = "8990c226ddc7a0d906a0defd41d5bd9566f8fd05"  # upstream/test-kimi-k31

VLLM_REPO = "vllm-project/vllm"
VLLM_V0251_SHA = "752a3a504485790a2e8491cacbb35c137339ad34"  # Vime CUDA base image tag
VLLM_ROCM_PIN_SHA = "43914dd743ab0500abcd69fe072e02465c944dcf"  # Vime ROCm VLLM_TAG 43914dd74
VLLM_V0340_SHA = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"  # newest tag with KimiK31 registered

MEGATRON_REPO = "NVIDIA/Megatron-LM"
MEGATRON_PIN_SHA = "1dcf0dafa884ad52ffb243625717a3471643e087"
MBRIDGE_REPO = "ISEEKYAN/mbridge"
MBRIDGE_PIN_SHA = "89eb10887887bc74853f89a4de258c0702932a1c"
MEGATRON_BRIDGE_REPO = "radixark/Megatron-Bridge"
MEGATRON_BRIDGE_PIN_SHA = "07d61e1547a8356cc34928f7eb20226d2f9db3fa"

AUDITED_REPOS: Mapping[str, tuple[str, ...]] = {
    VIME_REPO: (VIME_MAIN_SHA,),
    VLLM_REPO: (VLLM_V0251_SHA, VLLM_ROCM_PIN_SHA, VLLM_V0340_SHA),
    MEGATRON_REPO: (MEGATRON_PIN_SHA,),
    MBRIDGE_REPO: (MBRIDGE_PIN_SHA,),
    MEGATRON_BRIDGE_REPO: (MEGATRON_BRIDGE_PIN_SHA,),
    RLK_REPO: (RLK_AUDIT_SHA,),
}

STATUS_MISSING = "missing"
STATUS_PARTIAL = "partial"
REQUIREMENT_STATUSES = frozenset({STATUS_MISSING, STATUS_PARTIAL})

EVIDENCE_PRESENT = "present"
EVIDENCE_ABSENT = "absent"
SEARCH_CONTENT = "content"
SEARCH_PATHS = "paths"

PR_SIDES = frozenset({"vime", "rl_kernel", "rollout_engine", "megatron"})
PR_STATES = frozenset({"open", "in_review", "in_progress", "draft", "not_started"})

_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_PLACEHOLDER = re.compile(r"todo|placeholder|unknown|dummy|fake|n/a|tbd|none", re.IGNORECASE)


class VimeFutureGateError(ValueError):
    """Fail-closed exception for malformed gate data or a refused baseline claim."""


# ----------------------------------------------------------------------------------------------
# RFC #924 item snapshot (issue body, 2026-12-07).  (name, pr_number or None, state)
# ----------------------------------------------------------------------------------------------
RFC_ITEM_SNAPSHOT: Mapping[int, tuple[str, int | None, str]] = {
    1: ("checkpoint_identity", None, "open"),
    3: ("native_miles_baseline", 986, "draft"),
    5: ("k31_arch_fingerprint", None, "open"),
    6: ("k31_operator_trace", 966, "in_review"),
    7: ("capacity_and_fixture", 970, "in_review"),
    8: ("embedding_norm_contract", None, "open"),
    9: ("deterministic_dense_projections", None, "open"),
    10: ("mxfp4_weight_dequant", None, "open"),
    11: ("kda_prefill_state", 930, "in_review"),
    12: ("kda_prefill_decode_parity", 930, "in_review"),
    13: ("kda_backward", 930, "in_review"),
    14: ("gated_mla_projection_rope", None, "open"),
    15: ("dsa_indexer_scores", None, "open"),
    16: ("dsa_topk_exact", 932, "in_review"),
    17: ("dsa_sparse_attention_fwd", None, "open"),
    18: ("dsa_sparse_attention_bwd", 971, "in_review"),
    19: ("hybrid_state_cache", 967, "in_review"),
    20: ("moe_router_top16", 958, "in_review"),
    21: ("latent_expert_mapping", None, "open"),
    22: ("mxfp4_grouped_expert_gemm", None, "open"),
    23: ("situ_glu_activation", 931, "in_review"),
    24: ("attnres_residual", 935, "in_review"),
    25: ("all_linear_expert_lora", 968, "in_review"),
    26: ("lm_head_selected_logp", None, "open"),
    40: ("sglang_rollout_adapter", None, "open"),
    41: ("miles_weight_sync_audit", 979, "in_review"),
    42: ("miles_mode_switch", 980, "in_review"),
    44: ("vllm_rocm_rollout_adapter", None, "open"),
    50: ("ablation_lora_sync", 972, "in_review"),
    58: ("moonvit_vision_trace", 973, "in_review"),
    59: ("vision_merge_mask", 969, "in_review"),
    60: ("multimodal_rl_full_chain", None, "in_progress"),
}


@dataclass(frozen=True)
class EvidenceRef:
    """One machine-checkable piece of evidence.

    ``present`` evidence pins a ``path:line`` whose text contains ``excerpt``.  ``absent``
    evidence lists the regex ``patterns`` that were searched (case-insensitive) in ``scope`` of
    the tree at ``sha`` (file contents, or file paths for repos only audited via a tree listing)
    and found nothing.
    """

    kind: str
    repo: str
    sha: str
    scope: str = ""
    path: str = ""
    line: int = 0
    excerpt: str = ""
    patterns: tuple[str, ...] = ()
    search: str = SEARCH_CONTENT
    note: str = ""

    def validate(self) -> None:
        if self.repo not in AUDITED_REPOS:
            raise VimeFutureGateError(f"evidence repo {self.repo!r} is not an audited repo")
        if self.sha not in AUDITED_REPOS[self.repo]:
            raise VimeFutureGateError(f"evidence sha {self.sha!r} is not audited for {self.repo}")
        if not _HEX40.match(self.sha):
            raise VimeFutureGateError(f"evidence sha {self.sha!r} is not a 40-char SHA")
        if self.kind == EVIDENCE_PRESENT:
            if not self.path or self.line < 1 or not self.excerpt.strip():
                raise VimeFutureGateError(
                    f"present evidence needs path, line >= 1 and excerpt: {self.path!r}"
                )
            if self.patterns:
                raise VimeFutureGateError("present evidence must not carry absence patterns")
        elif self.kind == EVIDENCE_ABSENT:
            if not self.patterns or not all(p.strip() for p in self.patterns):
                raise VimeFutureGateError("absent evidence needs non-empty search patterns")
            if self.search not in (SEARCH_CONTENT, SEARCH_PATHS):
                raise VimeFutureGateError(f"invalid search mode {self.search!r}")
            if self.line or self.excerpt:
                raise VimeFutureGateError("absent evidence must not carry a line or excerpt")
            for pattern in self.patterns:
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise VimeFutureGateError(f"bad absence pattern {pattern!r}: {exc}") from exc
        else:
            raise VimeFutureGateError(f"invalid evidence kind {self.kind!r}")

    def citation(self) -> str:
        short = self.sha[:8]
        if self.kind == EVIDENCE_PRESENT:
            return f"{self.repo}@{short}:{self.path}:{self.line}"
        where = self.scope or "<tree>"
        return (
            f"absent: searched patterns {list(self.patterns)} ({self.search}) in "
            f"{where} of {self.repo} tree SHA {self.sha}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "repo": self.repo,
            "sha": self.sha,
            "scope": self.scope,
            "path": self.path,
            "line": self.line,
            "excerpt": self.excerpt,
            "patterns": list(self.patterns),
            "search": self.search,
            "note": self.note,
            "citation": self.citation(),
        }


@dataclass(frozen=True)
class RequiredPR:
    """The change that would close a gap.  ``pr_number`` is None when none is open yet."""

    side: str
    repo: str
    summary: str
    rfc_item: int | None = None
    pr_number: int | None = None
    state: str = "not_started"

    def validate(self) -> None:
        if self.side not in PR_SIDES:
            raise VimeFutureGateError(f"invalid PR side {self.side!r}")
        if self.state not in PR_STATES:
            raise VimeFutureGateError(f"invalid PR state {self.state!r}")
        if not self.summary.strip() or not self.repo.strip():
            raise VimeFutureGateError("required PR needs a repo and a summary")
        if self.rfc_item is not None and not 1 <= self.rfc_item <= 61:
            raise VimeFutureGateError(f"rfc_item {self.rfc_item} outside 1..61")
        if self.pr_number is not None and self.pr_number <= 0:
            raise VimeFutureGateError("pr_number must be positive")
        if self.pr_number is None and self.state in ("in_review", "draft"):
            raise VimeFutureGateError(f"state {self.state!r} requires a PR number")
        if self.side == "rl_kernel":
            if self.rfc_item is None:
                if self.pr_number is not None or self.state != "not_started":
                    raise VimeFutureGateError("an rl_kernel PR without an RFC item must be new")
                return
            if self.rfc_item not in RFC_ITEM_SNAPSHOT:
                raise VimeFutureGateError(f"item {self.rfc_item} is missing from the snapshot")
            name, number, state = RFC_ITEM_SNAPSHOT[self.rfc_item]
            if (self.pr_number, self.state) != (number, state):
                raise VimeFutureGateError(
                    f"item {self.rfc_item} ({name}) snapshot is PR {number}/{state}, "
                    f"got {self.pr_number}/{self.state}"
                )

    def label(self) -> str:
        item = f"item {self.rfc_item:02d}" if self.rfc_item else "no RFC item"
        pr = f"PR #{self.pr_number}" if self.pr_number else "no PR yet"
        return f"[{self.side}] {item}, {pr} ({self.state}): {self.summary}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "repo": self.repo,
            "summary": self.summary,
            "rfc_item": self.rfc_item,
            "pr_number": self.pr_number,
            "state": self.state,
            "label": self.label(),
        }


@dataclass(frozen=True)
class VimeRequirement:
    """One K3.1 requirement Vime does not meet."""

    id: str
    area: str
    vime_gap: str
    evidence: tuple[EvidenceRef, ...]
    required_prs: tuple[RequiredPR, ...]
    status: str = STATUS_MISSING

    def validate(self) -> None:
        if not re.match(r"^V\d{2}$", self.id):
            raise VimeFutureGateError(f"requirement id {self.id!r} must look like V01")
        if self.status not in REQUIREMENT_STATUSES:
            raise VimeFutureGateError(f"{self.id}: invalid status {self.status!r}")
        if not self.area.strip() or not self.vime_gap.strip():
            raise VimeFutureGateError(f"{self.id}: area and vime_gap are required")
        if not self.evidence:
            raise VimeFutureGateError(f"{self.id}: at least one evidence entry is required")
        if not any(e.kind == EVIDENCE_ABSENT or e.repo == VIME_REPO for e in self.evidence):
            raise VimeFutureGateError(f"{self.id}: needs Vime-side or absence evidence")
        if not self.required_prs:
            raise VimeFutureGateError(f"{self.id}: at least one required PR is required")
        for ev in self.evidence:
            ev.validate()
        for pr in self.required_prs:
            pr.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "area": self.area,
            "status": self.status,
            "vime_gap": self.vime_gap,
            "evidence": [e.to_dict() for e in self.evidence],
            "required_prs": [p.to_dict() for p in self.required_prs],
        }


def _rlk(item: int, summary: str) -> RequiredPR:
    _, number, state = RFC_ITEM_SNAPSHOT[item]
    return RequiredPR("rl_kernel", RLK_REPO, summary, item, number, state)


def _vime_pr(summary: str) -> RequiredPR:
    return RequiredPR("vime", VIME_REPO, summary)


def _vime_at(path: str, line: int, excerpt: str, note: str = "") -> EvidenceRef:
    return EvidenceRef(EVIDENCE_PRESENT, VIME_REPO, VIME_MAIN_SHA, path=path, line=line,
                       excerpt=excerpt, note=note)  # fmt: skip


def _vime_absent(scope: str, *patterns: str, note: str = "") -> EvidenceRef:
    return EvidenceRef(EVIDENCE_ABSENT, VIME_REPO, VIME_MAIN_SHA, scope=scope,
                       patterns=tuple(patterns), note=note)  # fmt: skip


_NO_K31_NAMES = (
    r"kimi[_-]?k3",
    r"kimik3",
    r"kimi_linear",
    r"KimiLinear",
    r"k3\.1",
    r"\bk31\b",
)

_ABSENT_VLLM_K3 = (r"KimiK3",)

K31_VIME_REQUIREMENTS: tuple[VimeRequirement, ...] = (
    VimeRequirement(
        id="V01",
        area="model registry / Megatron model provider",
        vime_gap=(
            "No Kimi-K3.1 (or kimi_linear / kimi_k3) entry anywhere in Vime's model scripts, "
            "mbridge plugins or Megatron model providers. The only Kimi recipes are the K2 "
            "MLA/DeepSeek-V3-style scripts (61 layers, 384 experts, top-8), which cannot "
            "describe the 93-layer 69 KDA + 24 Gated DSA K3.1 schedule."
        ),
        evidence=(
            _vime_absent(".", *_NO_K31_NAMES, note="whole tree, file contents"),
            _vime_at("scripts/models/kimi-k2-thinking.sh", 30, "--multi-latent-attention"),
            _vime_at("scripts/models/kimi-k2-thinking.sh", 45, "--num-experts 384"),
            _vime_at(
                "vime_plugins/mbridge/__init__.py",
                12,
                "__all__ = [",
                note="exports 10 bridges, none Kimi",
            ),
        ),
        required_prs=(
            _vime_pr("Add a Kimi-K3.1 Megatron provider and scripts/models/kimi-k3.1.sh recipe"),
            _rlk(1, "pin the exact K3.1 checkpoint revision the Vime recipe will load"),
            _rlk(5, "93-layer schedule fingerprint the Vime provider must reproduce"),
            _rlk(7, "4-layer and 13-layer fixtures for provider bring-up"),
        ),
    ),
    VimeRequirement(
        id="V02",
        area="HF<->Megatron weight converter",
        vime_gap=(
            "convert_to_hf dispatches on a fixed list of model names and raises "
            "'Unsupported model' for everything else; no K3.1 converter or mbridge bridge "
            "exists, so Vime's weight sync cannot export K3.1 tensors. Miles ships one "
            "(miles_plugins/mbridge/kimi_k31.py, PR #4666) that Vime could port."
        ),
        evidence=(
            _vime_at(
                "vime/backends/megatron_utils/megatron_to_hf/__init__.py",
                34,
                "def _convert_to_hf_core",
            ),
            _vime_at(
                "vime/backends/megatron_utils/megatron_to_hf/__init__.py",
                62,
                'raise ValueError(f"Unsupported model: {model_name}")',
            ),
            EvidenceRef(
                EVIDENCE_ABSENT,
                MBRIDGE_REPO,
                MBRIDGE_PIN_SHA,
                scope="<tree listing>",
                patterns=(r"kimi", r"kda", r"moonshot"),
                search=SEARCH_PATHS,
                note="Vime pins this mbridge in docker/Dockerfile:52",
            ),
            EvidenceRef(
                EVIDENCE_PRESENT,
                MEGATRON_BRIDGE_REPO,
                MEGATRON_BRIDGE_PIN_SHA,
                path="src/megatron/bridge/models/kimi/kimi_bridge.py",
                line=36,
                excerpt='source="KimiK2ForCausalLM"',
                note="the pinned Megatron-Bridge only knows K2, not K3.1",
            ),
        ),
        required_prs=(
            _vime_pr("Add a K3.1 mbridge bridge and a megatron_to_hf converter (+ dispatch entry)"),
            _rlk(5, "arch fingerprint used to reject stale K3 layouts during conversion"),
            _rlk(41, "adapter-only streaming, expert shard/rank checksum and policy version audit"),
        ),
    ),
    VimeRequirement(
        id="V03",
        area="KDA linear attention with conv state",
        vime_gap=(
            "No KDA (Kimi Delta Attention) module. The nearest Vime code is the Qwen "
            "Gated-DeltaNet wrapper, which is a different recurrence (scalar vs "
            "channel-wise gate) with a different conv/state layout. The pinned Megatron-LM "
            "has gated_delta_net.py but no KDA."
        ),
        evidence=(
            _vime_absent(
                ".", r"\bkda\b", r"kimidelta", r"kimi_delta", r"KimiDeltaAttention", r"kda_"
            ),
            _vime_at("vime_plugins/models/qwen3_next.py", 25, "class Qwen3NextGatedDeltaNet"),
            _vime_at(
                "vime_plugins/models/qwen_gdn_backend.py", 28, "def get_chunk_gated_delta_rule"
            ),
            EvidenceRef(
                EVIDENCE_ABSENT,
                MEGATRON_REPO,
                MEGATRON_PIN_SHA,
                scope="megatron/core/**",
                patterns=(r"megatron/core/.*(kda|kimi)",),
                search=SEARCH_PATHS,
                note="pinned Megatron-LM has megatron/core/ssm/gated_delta_net.py only",
            ),
        ),
        required_prs=(
            _vime_pr(
                "Add KDA layer spec (conv state + recurrent state) to Vime's Megatron plugins"
            ),
            _rlk(11, "KDA chunk scan / recurrent state update (stricter arithmetic)"),
            _rlk(12, "KDA chunked prefill vs token decode parity"),
            _rlk(13, "KDA backward for the LoRA trainer"),
            _rlk(19, "hybrid KDA state + DSA cache layout, prefill/decode handoff"),
        ),
    ),
    VimeRequirement(
        id="V04",
        area="Gated DSA + 32x128 indexer, top-2048",
        vime_gap=(
            "Vime has a DeepSeek-V3.2/GLM-5 DSA path (tilelang indexer + sparse MLA) and the "
            "deepseek_v32 bridge, but no output-gated DSA and no K3.1 indexer contract "
            "(32 x 128-dim heads, 2048 keys). It is an analogue to extend, not K3.1 support."
        ),
        evidence=(
            _vime_at("vime_plugins/mbridge/deepseek_v32.py", 8, "class DeepseekV32Bridge"),
            _vime_at("vime_plugins/models/glm5/glm5.py", 75, "class DSAMultiLatentAttention"),
            _vime_at("vime_plugins/models/glm5/glm5.py", 29, "lighting_indexer"),
            _vime_absent(
                "vime vime_plugins scripts docs",
                r"gated_dsa",
                r"dsa_gate",
                r"gated[_-]sparse",
                note="no output-gated DSA variant",
            ),
        ),
        required_prs=(
            _vime_pr("Add Gated-DSA attention spec reusing the GLM-5 indexer scaffolding"),
            _rlk(14, "gated MLA projections / RoPE"),
            _rlk(15, "32-head DSA indexer scores"),
            _rlk(16, "deterministic top-2048 selection"),
            _rlk(17, "sparse attention forward"),
            _rlk(18, "sparse attention backward"),
        ),
        status=STATUS_PARTIAL,
    ),
    VimeRequirement(
        id="V05",
        area="AttnRes residual",
        vime_gap="No attention-residual (AttnRes, block-of-12) implementation or recipe flag.",
        evidence=(
            _vime_absent(".", r"attn_?res", r"attention_?residual", r"AttnRes"),
            _vime_at(
                "scripts/models/kimi-k2-thinking.sh", 1, "NLAYERS=61", note="plain layer loop only"
            ),
        ),
        required_prs=(
            _vime_pr("Add AttnRes decoder-block spec to Vime's Megatron plugins"),
            _rlk(24, "AttnRes block-of-12 contract incl. backward"),
        ),
    ),
    VimeRequirement(
        id="V06",
        area="SiTU-GLU activation",
        vime_gap="No SiTU-GLU activation; Vime's recipes only expose --swiglu.",
        evidence=(
            _vime_absent(".", r"situ[_-]?glu", r"situglu"),
            _vime_at("scripts/models/kimi-k2-thinking.sh", 26, "--swiglu"),
        ),
        required_prs=(
            _vime_pr("Add a SiTU-GLU activation hook for the K3.1 MLP / experts"),
            _rlk(23, "SiTU-GLU forward/backward (beta / linear-beta)"),
        ),
    ),
    VimeRequirement(
        id="V07",
        area="latent MoE: 896 experts, top-16, sigmoid router with e_score_correction_bias",
        vime_gap=(
            "No latent-MoE layer. The largest recipe is 512 experts (qwen3-next, top-10); K3.1 "
            "needs 896 routed experts, top-16, 2 shared experts. The router-bias key "
            "e_score_correction_bias is already mapped by other converters, so the router "
            "export is a partial analogue; the latent dimensions are not."
        ),
        evidence=(
            _vime_absent(
                ".",
                r"latent_moe",
                r"moe_latent",
                r"latent_expert",
                r"moe-latent",
                r"latent-moe",
                r"num-latent",
            ),
            _vime_absent("scripts", r"num-experts (89|9[0-9]|[0-9]{4})", note="no recipe >= 890"),
            _vime_at(
                "vime/backends/megatron_utils/megatron_to_hf/deepseekv3.py",
                131,
                "e_score_correction_bias",
            ),
        ),
        required_prs=(
            _vime_pr("Add latent-MoE layer spec + K3.1 router/expert export to the converter"),
            _rlk(20, "896-expert sigmoid router, stable top-16"),
            _rlk(21, "latent expert dimensions, shared experts, dense-first-layer"),
        ),
        status=STATUS_PARTIAL,
    ),
    VimeRequirement(
        id="V08",
        area="MXFP4 compressed-tensors expert format",
        vime_gap=(
            "quantize_params handles fp8 and int4 compressed-tensors only; any other "
            "quant_method (e.g. mxfp4) silently passes BF16 params through. That is exactly the "
            "silent BF16 substitution RFC #924 item 10 forbids. MXFP4 appears only in an "
            "offline GPT-OSS dequant tool."
        ),
        evidence=(
            _vime_at(
                "vime/backends/megatron_utils/megatron_to_hf/processors/__init__.py",
                14,
                "only int4 at the moment",
            ),
            _vime_at(
                "vime/backends/megatron_utils/megatron_to_hf/processors/__init__.py",
                17,
                "pass through BF16 params as-is",
            ),
            _vime_at("tools/preprocess_gpt_oss.py", 26, "def dequantize_mxfp4"),
            _vime_absent(
                "vime vime_plugins scripts",
                r"mxfp4_dequant",
                r"quantize_params_mxfp4",
                r"mxfp4.*quant",
                r"e2m1",
            ),
        ),
        required_prs=(
            _vime_pr("Add an MXFP4 quantizer/loader and fail closed on unknown quant methods"),
            _rlk(10, "MXFP4 packed weights/scales dequant with reproducible epilogues"),
            _rlk(22, "MXFP4 grouped expert GEMM, deterministic EP combine"),
        ),
    ),
    VimeRequirement(
        id="V09",
        area="routed-expert LoRA and adapter-only weight sync",
        vime_gap=(
            "Vime has no LoRA/PEFT support at all (only MLA q_lora_rank / kv_lora_rank "
            "flags) and its weight update streams full HF tensors, so neither routed-expert "
            "LoRA nor adapter-only sync exists. Miles has both (PR #4667)."
        ),
        evidence=(
            _vime_absent(
                "vime vime_plugins scripts train.py train_async.py",
                r"\blora_(rank|alpha|adapter)",
                r"enable_lora",
                r"--lora\b",
                r"\bpeft\b",
                r"LoraConfig",
                r"LoRARequest",
                r"adapter[_-]only",
            ),
            _vime_at(
                "vime/backends/megatron_utils/update_weight/update_weight_from_tensor.py",
                106,
                "class UpdateWeightFromTensor",
                note="full-tensor update path",
            ),
        ),
        required_prs=(
            _vime_pr("Add LoRA training + adapter-only weight sync + vLLM LoRA loading to Vime"),
            _rlk(25, "all-linear/expert LoRA arithmetic epilogues, no base merge"),
            _rlk(41, "adapter-only streaming, expert shard checksum, policy version"),
            _rlk(50, "same-version vs stale adapter ablation"),
        ),
    ),
    VimeRequirement(
        id="V10",
        area="rollout engine K3.1 support",
        vime_gap=(
            "Vime's only rollout backend is vLLM (vime/backends has megatron_utils and "
            "vllm_utils; SGLang is mentioned only in comments). Its CUDA base image pins vLLM "
            "v0.25.1 and its ROCm build pins vLLM 43914dd74; neither registers "
            "KimiK3/KimiK31 (they only know KimiLinear, KimiVL, KimiK25). vLLM v0.34.0 does "
            "register KimiK31ForConditionalGeneration, so the pin must move (and Vime's "
            "docker/patch/*/vllm.patch be rebased)."
        ),
        evidence=(
            _vime_at("docker/Dockerfile", 1, "vllm/vllm-openai:v0.25.1"),
            _vime_at("docker/Dockerfile.rocm", 157, 'VLLM_TAG="43914dd74"'),
            _vime_at("vime/backends/vllm_utils/vllm_engine.py", 124, "class VLLMEngine"),
            EvidenceRef(
                EVIDENCE_ABSENT,
                VLLM_REPO,
                VLLM_V0251_SHA,
                scope="vllm/model_executor/models/registry.py",
                patterns=_ABSENT_VLLM_K3,
                note="Vime CUDA base image tag v0.25.1",
            ),
            EvidenceRef(
                EVIDENCE_ABSENT,
                VLLM_REPO,
                VLLM_ROCM_PIN_SHA,
                scope="vllm/model_executor/models/registry.py",
                patterns=_ABSENT_VLLM_K3,
                note="Vime ROCm VLLM_TAG",
            ),
            EvidenceRef(
                EVIDENCE_PRESENT,
                VLLM_REPO,
                VLLM_V0340_SHA,
                path="vllm/model_executor/models/registry.py",
                line=493,
                excerpt='"KimiK31ForConditionalGeneration"',
                note="first audited tag that registers K3.1; earlier tags not bisected",
            ),
        ),
        required_prs=(
            _vime_pr(
                "Bump Vime's CUDA/ROCm vLLM pins to a K3.1-capable release; rebase vllm.patch"
            ),
            RequiredPR(
                "rollout_engine",
                VLLM_REPO,
                "K3.1 architecture registered (present in v0.34.0; no Vime-side change needed)",
            ),
            _rlk(44, "strict vLLM ROCm DSA/KDA/MXFP4/LoRA rollout adapter (ROCm side)"),
        ),
    ),
    VimeRequirement(
        id="V11",
        area="MoonViT-V2 multimodal path",
        vime_gap=(
            "No MoonViT / Kimi vision path. Vime's VLM support is Qwen3-VL and GLM-4V-MoE "
            "through Megatron-Bridge; nothing builds Kimi image tokens. Phase B (optional)."
        ),
        evidence=(
            _vime_absent(".", r"moonvit", r"moon_vit", r"moon-vit"),
            _vime_at("vime_plugins/megatron_bridge/glm4v_moe.py", 173, "class Glm4vMoeVLModel"),
        ),
        required_prs=(
            _vime_pr("Add a Kimi-K3.1 VLM bridge (MoonViT-V2 encoder + soft-token merge)"),
            _rlk(58, "MoonViT-V2 image encoder / visual-token trace"),
            _rlk(59, "deterministic soft-token injection and masks"),
            _rlk(60, "multimodal full-chain RL gate"),
        ),
    ),
    VimeRequirement(
        id="V12",
        area="RL-Kernel Vime providers bind only selected-logp and ROCm attention",
        vime_gap=(
            "The RL-Kernel side of Vime exposes exactly two provider families: selected "
            "logprob (CUDA: PyTorch tile reference or SM90 linear_logp; ROCm: native tile "
            "kernel) and a ROCm-only strict attention provider. No provider exists for KDA, "
            "Gated DSA, AttnRes, SiTU-GLU, latent MoE / MXFP4 or MoonViT, and the attention "
            "provider has no CUDA path. K3.1 logp at vocab 163840 is covered by item 26 "
            "(still open) plus this item's CUDA evidence."
        ),
        evidence=(
            EvidenceRef(
                EVIDENCE_PRESENT,
                RLK_REPO,
                RLK_AUDIT_SHA,
                path="rl_engine/integrations/orchestrators/vime/providers/logp.py",
                line=190,
                excerpt="def provider(request: Any) -> ProviderResult:",
            ),
            EvidenceRef(
                EVIDENCE_PRESENT,
                RLK_REPO,
                RLK_AUDIT_SHA,
                path="rl_engine/integrations/orchestrators/vime/providers/attention.py",
                line=40,
                excerpt="from rl_engine.backends.rocm.attention.flash_attn import BACKEND_ID",
                note="attention provider imports the ROCm backend only",
            ),
            EvidenceRef(
                EVIDENCE_ABSENT,
                RLK_REPO,
                RLK_AUDIT_SHA,
                scope="rl_engine/integrations/orchestrators/vime",
                patterns=(r"\bkda\b", r"attnres", r"situ_?glu", r"moonvit", r"mxfp4", r"latent"),
                note="no K3.1 provider modules in the Vime integration directory",
            ),
        ),
        required_prs=(
            _rlk(26, "LM-head selected logp (K3.1 vocab 163840) - Vime logp provider binding"),
            _rlk(42, "Off/Audit/Strict mode switch pattern to reuse for a Vime K3.1 mode"),
            _rlk(6, "per-layer operator trace the smoke's recompute provenance should reuse"),
            RequiredPR(
                "rl_kernel",
                RLK_REPO,
                "Vime provider entry points for KDA/DSA/AttnRes/SiTU-GLU/MoE/MXFP4 "
                "(new RL-Kernel PR, after the ops above merge)",
            ),
        ),
        status=STATUS_PARTIAL,
    ),
    VimeRequirement(
        id="V13",
        area="K3.1 recipe and independent full train+rollout smoke",
        vime_gap=(
            "There is no K3.1 recipe, no checkpoint pin and no Vime run that trains and "
            "rolls out K3.1. The only Vime evidence in RL-Kernel is the Qwen3-8B TP4/CP2 "
            "companion patch; its tested commit (4a25438f) cannot be fetched from GitHub and "
            "the patch touches no model, converter or rollout-engine file."
        ),
        evidence=(
            EvidenceRef(
                EVIDENCE_PRESENT,
                RLK_REPO,
                RLK_AUDIT_SHA,
                path="examples/vime_qwen3_8b_tp4_cp2_200/companion_patches/sources.json",
                line=4,
                excerpt='"base": "c80200e7aef08edc918e50a3998ea981bd689934"',
            ),
            EvidenceRef(
                EVIDENCE_PRESENT,
                RLK_REPO,
                RLK_AUDIT_SHA,
                path="examples/vime_qwen3_8b_tp4_cp2_200/companion_patches/sources.json",
                line=5,
                excerpt='"tested_commit": "4a25438f5172aa75a076a51574a0564937757aa1"',
            ),
            _vime_absent(
                "scripts examples",
                *_NO_K31_NAMES,
                note="no K3.1 recipe or example",
            ),
        ),
        required_prs=(
            _vime_pr("K3.1 recipe + CI smoke producing the artifact validated by this gate"),
            _rlk(3, "native Miles baseline: the real-update + adapter-sync procedure to mirror"),
            _rlk(42, "Strict/Audit mode with independently recomputed logprobs"),
        ),
    ),
)


# ----------------------------------------------------------------------------------------------
# Provider coverage matrix: which K3.1 ops a Vime provider would still need.
# ----------------------------------------------------------------------------------------------
PROVIDER_PRESENT = "present"
PROVIDER_MISSING = "MISSING"


@dataclass(frozen=True)
class OpProviderRow:
    op: str
    rfc_items: tuple[int, ...]
    vime_provider: str  # PROVIDER_PRESENT or PROVIDER_MISSING
    provider_path: str
    note: str

    def rlk_prs(self) -> tuple[str, ...]:
        out = []
        for item in self.rfc_items:
            name, number, state = RFC_ITEM_SNAPSHOT[item]
            out.append(f"{item:02d} {name}: " + (f"PR #{number}" if number else state))
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "rfc_items": list(self.rfc_items),
            "rlk_prs": list(self.rlk_prs()),
            "vime_provider": self.vime_provider,
            "provider_path": self.provider_path,
            "note": self.note,
        }


_PROVIDER_DIR = "rl_engine/integrations/orchestrators/vime/providers"
K31_VIME_PROVIDER_MATRIX: tuple[OpProviderRow, ...] = (
    OpProviderRow(
        "selected logprob (LM head, vocab 163840)",
        (26,),
        PROVIDER_PRESENT,
        f"{_PROVIDER_DIR}/logp.py + linear_logp_provider.py",
        "binds; K3.1-shape evidence in this item's CUDA run",
    ),
    OpProviderRow(
        "dense attention core (post-RoPE Q/K/V)",
        (14,),
        PROVIDER_PRESENT,
        f"{_PROVIDER_DIR}/attention.py",
        "ROCm AITER strict runtime only; no CUDA path, not K3.1 (gated MLA) arithmetic",
    ),
    OpProviderRow("KDA scan / decode / backward", (11, 12, 13, 19), PROVIDER_MISSING, "", ""),
    OpProviderRow(
        "Gated DSA indexer + top-2048 + sparse attention",
        (15, 16, 17, 18),
        PROVIDER_MISSING,
        "",
        "",
    ),
    OpProviderRow("AttnRes residual", (24,), PROVIDER_MISSING, "", ""),
    OpProviderRow("SiTU-GLU", (23,), PROVIDER_MISSING, "", ""),
    OpProviderRow("latent MoE router / expert mapping", (20, 21), PROVIDER_MISSING, "", ""),
    OpProviderRow("MXFP4 dequant / grouped expert GEMM", (10, 22), PROVIDER_MISSING, "", ""),
    OpProviderRow("expert / all-linear LoRA epilogues", (25,), PROVIDER_MISSING, "", ""),
    OpProviderRow("MoonViT-V2 vision encoder + merge", (58, 59), PROVIDER_MISSING, "", "Phase B"),
)


# ----------------------------------------------------------------------------------------------
# Strict schema of the future independent full train+rollout smoke artifact.
# ----------------------------------------------------------------------------------------------
SMOKE_TOP_FIELDS = (
    "schema_version",
    "platform",
    "vime",
    "rl_kernel",
    "checkpoint",
    "rollout_engine",
    "optimizer_update",
    "logprobs",
    "artifacts",
    "covered_requirement_ids",
)
SMOKE_SECTION_FIELDS: Mapping[str, tuple[str, ...]] = {
    "vime": ("repo", "commit"),
    "rl_kernel": ("commit",),
    "checkpoint": ("repo_id", "revision"),
    "rollout_engine": ("name", "version", "supports_k31_architecture"),
    "optimizer_update": (
        "policy_version_before",
        "policy_version_after",
        "optimizer_steps",
        "weights_sha256_before",
        "weights_sha256_after",
        "rollout_refreshed_policy_version",
    ),
    "logprobs": (
        "tokens_compared",
        "mismatched_tokens",
        "trainer_source",
        "copied_from_rollout",
        "trainer_policy_version",
        "rollout_policy_version",
        "trainer_forward_calls",
        "trainer_logprobs_sha256",
        "rollout_logprobs_sha256",
        "recompute_trace_sha256",
    ),
}
SMOKE_REQUIRED_ARTIFACTS = (
    "vime_train_log",
    "rollout_log",
    "optimizer_update_log",
    "trainer_logprobs",
    "rollout_logprobs",
    "recompute_trace",
)
SMOKE_PLATFORMS = frozenset({"cuda", "rocm"})
SMOKE_ROLLOUT_ENGINES = frozenset({"vllm", "sglang"})
SMOKE_TRAINER_SOURCE = "independent_recompute"
SMOKE_CHECKPOINT_REPO_IDS = frozenset({"moonshotai/Kimi-K3.1-Pro"})


@dataclass(frozen=True)
class SmokeValidation:
    valid: bool
    errors: tuple[str, ...]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_hex(value: Any, pattern: re.Pattern[str]) -> bool:
    if not isinstance(value, str) or not pattern.match(value):
        return False
    return len(set(value)) > 1  # reject 000..0 / aaa..a placeholders


def _section(artifact: Mapping[str, Any], name: str, errors: list[str]) -> Mapping[str, Any]:
    value = artifact.get(name)
    if not isinstance(value, Mapping):
        errors.append(f"{name}: missing or not an object")
        return {}
    expected = set(SMOKE_SECTION_FIELDS[name])
    for missing in sorted(expected - set(value)):
        errors.append(f"{name}.{missing}: missing")
    for extra in sorted(set(value) - expected):
        errors.append(f"{name}.{extra}: unexpected field")
    return value


def _nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not _PLACEHOLDER.search(value)


def validate_smoke_artifact(artifact: Any) -> SmokeValidation:
    """Validate a Vime K3.1 train+rollout smoke artifact.  Fails closed on any problem."""
    errors: list[str] = []
    try:
        _validate_smoke(artifact, errors)
    except Exception as exc:  # noqa: BLE001 - fail closed on malformed input of any shape
        errors.append(f"validator error: {type(exc).__name__}: {exc}")
    return SmokeValidation(valid=not errors, errors=tuple(errors))


def _validate_smoke(artifact: Any, errors: list[str]) -> None:
    if not isinstance(artifact, Mapping):
        errors.append("artifact: not an object")
        return
    for missing in sorted(set(SMOKE_TOP_FIELDS) - set(artifact)):
        errors.append(f"{missing}: missing")
    for extra in sorted(set(artifact) - set(SMOKE_TOP_FIELDS)):
        errors.append(f"{extra}: unexpected field")
    if artifact.get("schema_version") != VIME_SMOKE_SCHEMA_VERSION:
        errors.append(f"schema_version: must be {VIME_SMOKE_SCHEMA_VERSION!r}")
    if artifact.get("platform") not in SMOKE_PLATFORMS:
        errors.append(f"platform: must be one of {sorted(SMOKE_PLATFORMS)}")

    vime = _section(artifact, "vime", errors)
    if vime.get("repo") != VIME_REPO:
        errors.append(f"vime.repo: must be {VIME_REPO!r}")
    if not _is_hex(vime.get("commit"), _HEX40):
        errors.append("vime.commit: must be a 40-char lowercase hex SHA")

    rlk = _section(artifact, "rl_kernel", errors)
    if not _is_hex(rlk.get("commit"), _HEX40):
        errors.append("rl_kernel.commit: must be a 40-char lowercase hex SHA")

    ckpt = _section(artifact, "checkpoint", errors)
    if ckpt.get("repo_id") not in SMOKE_CHECKPOINT_REPO_IDS:
        errors.append(f"checkpoint.repo_id: must be one of {sorted(SMOKE_CHECKPOINT_REPO_IDS)}")
    if not _is_hex(ckpt.get("revision"), _HEX40):
        errors.append("checkpoint.revision: must be a 40-char lowercase hex SHA")

    engine = _section(artifact, "rollout_engine", errors)
    if engine.get("name") not in SMOKE_ROLLOUT_ENGINES:
        errors.append(f"rollout_engine.name: must be one of {sorted(SMOKE_ROLLOUT_ENGINES)}")
    if not _nonempty_text(engine.get("version")):
        errors.append("rollout_engine.version: must be a non-placeholder string")
    if engine.get("supports_k31_architecture") is not True:
        errors.append("rollout_engine.supports_k31_architecture: must be true")

    upd = _section(artifact, "optimizer_update", errors)
    before, after = upd.get("policy_version_before"), upd.get("policy_version_after")
    if not _is_int(before) or before < 0:
        errors.append("optimizer_update.policy_version_before: must be an int >= 0")
    if not _is_int(after) or (_is_int(before) and after <= before):
        errors.append("optimizer_update.policy_version_after: must be an int > before")
    steps = upd.get("optimizer_steps")
    if not _is_int(steps) or steps < 1:
        errors.append("optimizer_update.optimizer_steps: must be an int >= 1")
    w_before, w_after = upd.get("weights_sha256_before"), upd.get("weights_sha256_after")
    for name, value in (("weights_sha256_before", w_before), ("weights_sha256_after", w_after)):
        if not _is_hex(value, _HEX64):
            errors.append(f"optimizer_update.{name}: must be a 64-char lowercase hex SHA-256")
    if _is_hex(w_before, _HEX64) and w_before == w_after:
        errors.append("optimizer_update: weights unchanged by the update (not a real update)")
    if not _is_int(upd.get("rollout_refreshed_policy_version")) or (
        _is_int(after) and upd.get("rollout_refreshed_policy_version") != after
    ):
        errors.append("optimizer_update.rollout_refreshed_policy_version: must equal after")

    lp = _section(artifact, "logprobs", errors)
    if lp.get("trainer_source") != SMOKE_TRAINER_SOURCE:
        errors.append(f"logprobs.trainer_source: must be {SMOKE_TRAINER_SOURCE!r}")
    if lp.get("copied_from_rollout") is not False:
        errors.append("logprobs.copied_from_rollout: must be false (RFC #924 rule 1)")
    tokens, mismatched = lp.get("tokens_compared"), lp.get("mismatched_tokens")
    if not _is_int(tokens) or tokens <= 0:
        errors.append("logprobs.tokens_compared: must be an int > 0")
    if not _is_int(mismatched) or mismatched < 0 or (_is_int(tokens) and mismatched > tokens):
        errors.append("logprobs.mismatched_tokens: must be an int in [0, tokens_compared]")
    for name in ("trainer_policy_version", "rollout_policy_version"):
        if not _is_int(lp.get(name)) or (_is_int(before) and lp.get(name) != before):
            errors.append(f"logprobs.{name}: must equal optimizer_update.policy_version_before")
    calls = lp.get("trainer_forward_calls")
    if not _is_int(calls) or calls < 1:
        errors.append("logprobs.trainer_forward_calls: must be an int >= 1 (real trainer forward)")
    for name in ("trainer_logprobs_sha256", "rollout_logprobs_sha256", "recompute_trace_sha256"):
        if not _is_hex(lp.get(name), _HEX64):
            errors.append(f"logprobs.{name}: must be a 64-char lowercase hex SHA-256")
    if lp.get("recompute_trace_sha256") in (
        lp.get("trainer_logprobs_sha256"),
        lp.get("rollout_logprobs_sha256"),
    ):
        errors.append("logprobs.recompute_trace_sha256: must be a distinct trace artifact")
    if (
        _is_hex(lp.get("trainer_logprobs_sha256"), _HEX64)
        and lp.get("trainer_logprobs_sha256") == lp.get("rollout_logprobs_sha256")
        and _is_int(mismatched)
        and mismatched != 0
    ):
        errors.append("logprobs: identical hashes but mismatched_tokens != 0 (inconsistent)")

    arts = artifact.get("artifacts")
    if not isinstance(arts, Mapping):
        errors.append("artifacts: missing or not an object")
    else:
        for name in SMOKE_REQUIRED_ARTIFACTS:
            if not _is_hex(arts.get(name), _HEX64):
                errors.append(f"artifacts.{name}: missing or not a 64-char lowercase hex SHA-256")
        for name in sorted(set(arts) - set(SMOKE_REQUIRED_ARTIFACTS)):
            if not _is_hex(arts[name], _HEX64):
                errors.append(f"artifacts.{name}: not a 64-char lowercase hex SHA-256")
        for art, field in (
            ("trainer_logprobs", "trainer_logprobs_sha256"),
            ("rollout_logprobs", "rollout_logprobs_sha256"),
            ("recompute_trace", "recompute_trace_sha256"),
        ):
            if arts.get(art) != lp.get(field):
                errors.append(f"artifacts.{art}: does not match logprobs.{field}")
        if _is_hex(arts.get("optimizer_update_log"), _HEX64) and arts.get(
            "optimizer_update_log"
        ) in (arts.get("trainer_logprobs"), arts.get("rollout_logprobs")):
            errors.append("artifacts.optimizer_update_log: must be a distinct artifact")

    covered = artifact.get("covered_requirement_ids")
    all_ids = {r.id for r in K31_VIME_REQUIREMENTS}
    if not isinstance(covered, (list, tuple)) or not all(isinstance(c, str) for c in covered):
        errors.append("covered_requirement_ids: must be a list of requirement ids")
    else:
        missing = sorted(all_ids - set(covered))
        unknown = sorted(set(covered) - all_ids)
        if missing:
            errors.append(f"covered_requirement_ids: does not cover {missing}")
        if unknown:
            errors.append(f"covered_requirement_ids: unknown ids {unknown}")


# ----------------------------------------------------------------------------------------------
# Gate evaluation and consistency with the item-02 framework support gate.
# ----------------------------------------------------------------------------------------------
def validate_requirements(
    requirements: tuple[VimeRequirement, ...] = K31_VIME_REQUIREMENTS,
) -> None:
    """Fail closed on malformed requirement / evidence / required-PR entries."""
    if not requirements:
        raise VimeFutureGateError("requirement list is empty")
    ids = [r.id for r in requirements]
    if len(ids) != len(set(ids)):
        raise VimeFutureGateError("duplicate requirement ids")
    for requirement in requirements:
        requirement.validate()


def check_framework_gate_consistency(
    records: tuple[FrameworkRevisionRecord, ...] = K31_FRAMEWORK_RECORDS,
    smoke_artifact: Any = None,
) -> tuple[str, ...]:
    """Return inconsistencies between this gate and item 02's framework support gate.

    Vime must be present, a ``future_gate`` record for ``RL-Align/vime``, and ``unsupported`` on
    every capability axis unless a valid smoke artifact is supplied.  An empty tuple means
    consistent.
    """
    errors: list[str] = []
    vime = [r for r in records if r.framework == "vime"]
    if len(vime) != 1:
        return (f"expected exactly one vime record in the framework support gate, got {len(vime)}",)
    record = vime[0]
    if record.repo != VIME_REPO:
        errors.append(f"framework gate vime repo is {record.repo!r}, expected {VIME_REPO!r}")
    if record.role != "future_gate":
        errors.append(f"framework gate vime role is {record.role!r}, expected 'future_gate'")
    if set(record.capabilities) != set(CAPABILITY_AXES):
        errors.append("framework gate vime capabilities do not cover the exact axes")
    non_unsupported = {a: t for a, t in record.capabilities.items() if t != "unsupported"}
    if non_unsupported and not validate_smoke_artifact(smoke_artifact).valid:
        errors.append(
            "framework gate marks vime as supported on "
            f"{sorted(non_unsupported)} without a valid smoke artifact"
        )
    if record.merged_to_main:
        errors.append("framework gate marks vime merged_to_main")
    return tuple(errors)


def evaluate_vime_gate(
    smoke_artifact: Any = None,
    *,
    records: tuple[FrameworkRevisionRecord, ...] = K31_FRAMEWORK_RECORDS,
    requirements: tuple[VimeRequirement, ...] = K31_VIME_REQUIREMENTS,
) -> dict[str, Any]:
    """Evaluate the Vime future gate.

    Returns ``status == BLOCKED`` (with every unmet requirement) unless ``smoke_artifact``
    passes :func:`validate_smoke_artifact` and the framework gate is consistent.  Only then
    is ``baseline_claim_allowed`` true.
    """
    validate_requirements(requirements)
    framework_errors = check_framework_gate_consistency(records, smoke_artifact)
    smoke = (
        SmokeValidation(False, ("no smoke artifact supplied",))
        if smoke_artifact is None
        else validate_smoke_artifact(smoke_artifact)
    )
    validated = smoke.valid and not framework_errors
    vime = next((r for r in records if r.framework == "vime"), None)
    return {
        "schema_version": VIME_FUTURE_GATE_SCHEMA_VERSION,
        "status": GATE_SMOKE_VALIDATED if validated else GATE_BLOCKED,
        "baseline_claim_allowed": validated,
        "smoke_supplied": smoke_artifact is not None,
        "smoke_valid": smoke.valid,
        "smoke_errors": list(smoke.errors) if smoke_artifact is not None else [],
        "unmet_requirements": [] if validated else [r.to_dict() for r in requirements],
        "unmet_requirement_ids": [] if validated else [r.id for r in requirements],
        "framework_gate_consistent": not framework_errors,
        "framework_gate_errors": list(framework_errors),
        "framework_gate_update_required": bool(
            validated and vime is not None and set(vime.capabilities.values()) == {"unsupported"}
        ),
        "audited": {
            "vime_main_sha": VIME_MAIN_SHA,
            "vime_main_tree_sha": VIME_MAIN_TREE_SHA,
            "vime_companion_base_sha": VIME_COMPANION_BASE_SHA,
            "vime_companion_tested_sha": VIME_COMPANION_TESTED_SHA,
            "date": AUDIT_DATE,
        },
    }


def assert_vime_baseline_claim_allowed(smoke_artifact: Any = None, **kwargs: Any) -> None:
    """Raise :class:`VimeFutureGateError` unless a Vime baseline claim is allowed."""
    result = evaluate_vime_gate(smoke_artifact, **kwargs)
    if not result["baseline_claim_allowed"]:
        reasons = result["smoke_errors"] + result["framework_gate_errors"]
        raise VimeFutureGateError(
            "no Vime K3.1 baseline claim: gate is "
            f"{result['status']} ({len(result['unmet_requirement_ids'])} unmet requirements); "
            + "; ".join(reasons[:5])
        )


__all__ = [
    "AUDITED_REPOS",
    "EvidenceRef",
    "GATE_BLOCKED",
    "GATE_SMOKE_VALIDATED",
    "K31_VIME_PROVIDER_MATRIX",
    "K31_VIME_REQUIREMENTS",
    "OpProviderRow",
    "RFC_ITEM_SNAPSHOT",
    "RequiredPR",
    "SMOKE_REQUIRED_ARTIFACTS",
    "SMOKE_SECTION_FIELDS",
    "SMOKE_TOP_FIELDS",
    "SmokeValidation",
    "VIME_FUTURE_GATE_SCHEMA_VERSION",
    "VIME_SMOKE_SCHEMA_VERSION",
    "VimeFutureGateError",
    "VimeRequirement",
    "assert_vime_baseline_claim_allowed",
    "check_framework_gate_consistency",
    "evaluate_vime_gate",
    "validate_requirements",
    "validate_smoke_artifact",
]
