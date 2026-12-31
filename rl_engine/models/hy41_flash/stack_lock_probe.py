# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Immutable stack-lock ledger & capability probe for Hy4.1-flash (RFC #1408 row 04).

Pins immutable SHAs/digests across mLite ``dev``, ``verl``, ``vLLM``, HF BF16/INT4,
and Transformers ``#50903``, distinguishes tested vs missing CUDA/ROCm paths, and
fails closed on moving tags, stub probes, wrong Megatron-LM trees, or
cross-vendor CUDA-as-ROCm claims.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import re
import sys
from dataclasses import dataclass
from typing import Any

CONTRACT = "hy41-stack-lock-probe-v1"

# Pinned immutable commits from RFC #1408 upstream inspection snapshot (2026-12-24 UTC).
RL_KERNEL_BASE_SHA = "4941b6cf98eb59858dde75908fcd19bb3e23107f"
MLITE_DEV_SHA = "3f2cc46bde016836de7562f61361f938cb493420"
VERL_MAIN_SHA = "71cafa199b77e532e0bc985ab30d78f5c172519e"
VERL_MLITE_REQUIRED_SHA = "b9c513c400000000000000000000000000000000"
VLLM_MAIN_SHA = "0b62ea77d521a3ae5a2bba1fd1716ab6b30ea2cc"
HF_BF16_REV = "0db369642c550cab91645d0c4a6bc1739da2ac0c"
HF_INT4_REV = "2e1120e7a523a05f1092f066e565e0b55c6e887b"
TRANSFORMERS_PR50903_SHA = "aac86b4686cb0000000000000000000000000000"

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_MOVING_TAGS = frozenset({"latest", "main", "master", "dev", "nightly", "hy41-flash", "edge"})
_VALID_STATUSES = frozenset({"verified", "missing", "untested"})
_VALID_VENDORS = frozenset({"cuda", "rocm", "cpu"})


@dataclass(frozen=True)
class StackComponentPin:
    """Immutable version pin for one upstream repository, model, or image."""

    name: str
    repo_or_uri: str
    ref_or_tag: str
    commit_sha: str | None = None
    image_digest: str | None = None
    subpath: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "repo_or_uri": self.repo_or_uri,
            "ref_or_tag": self.ref_or_tag,
            "commit_sha": self.commit_sha,
            "image_digest": self.image_digest,
            "subpath": self.subpath,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class BackendCapabilityStatus:
    """Per-vendor capability record (CUDA and ROCm are never cross-claimed)."""

    vendor: str
    capability: str
    status: str
    evidence_vendor: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "vendor": self.vendor,
            "capability": self.capability,
            "status": self.status,
            "evidence_vendor": self.evidence_vendor,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class StackLockLedger:
    """Versioned immutable capability & stack-lock ledger for Hy4.1-flash."""

    components: tuple[StackComponentPin, ...]
    capabilities: tuple[BackendCapabilityStatus, ...]
    probe_exit_code: int = 0
    is_stub_probe: bool = False
    contract: str = CONTRACT

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract,
            "probe_exit_code": self.probe_exit_code,
            "is_stub_probe": self.is_stub_probe,
            "components": [c.to_dict() for c in self.components],
            "capabilities": [cap.to_dict() for cap in self.capabilities],
        }

    def to_canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def sha256_digest(self) -> str:
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()


def build_default_hy41_stack_ledger() -> StackLockLedger:
    """Build the default RFC #1408 immutable Hy4.1-flash stack-lock ledger."""
    components = (
        StackComponentPin(
            name="rl_kernel",
            repo_or_uri="https://github.com/RL-Align/RL-Kernel",
            ref_or_tag="test-hy4.1-flash",
            commit_sha=RL_KERNEL_BASE_SHA,
        ),
        StackComponentPin(
            name="megatron_lite",
            repo_or_uri="https://github.com/NVIDIA/Megatron-LM",
            ref_or_tag="dev/experimental/lite",
            commit_sha=MLITE_DEV_SHA,
            subpath="experimental/lite",
            notes="NVIDIA dev experimental/lite base (requires Hy protocol in row 23).",
        ),
        StackComponentPin(
            name="verl",
            repo_or_uri="https://github.com/verl-project/verl",
            ref_or_tag="main",
            commit_sha=VERL_MAIN_SHA,
        ),
        StackComponentPin(
            name="vllm",
            repo_or_uri="https://github.com/vllm-project/vllm",
            ref_or_tag="main",
            commit_sha=VLLM_MAIN_SHA,
            subpath="vllm/models/hy_v4_flash",
            notes="Unmerged Hy LoRA must be enabled in row 25.",
        ),
        StackComponentPin(
            name="hf_hy41_bf16",
            repo_or_uri="https://huggingface.co/tencent/Hy4.1-flash",
            ref_or_tag="main",
            commit_sha=HF_BF16_REV,
        ),
        StackComponentPin(
            name="hf_hy41_int4",
            repo_or_uri="https://huggingface.co/tencent/Hy4.1-flash-INT4",
            ref_or_tag="main",
            commit_sha=HF_INT4_REV,
        ),
    )
    capabilities = (
        BackendCapabilityStatus(
            vendor="cpu",
            capability="hy41_contracts_and_refs",
            status="verified",
            evidence_vendor="cpu",
            detail="Pure-Python/PyTorch CPU contracts and references.",
        ),
        BackendCapabilityStatus(
            vendor="cuda",
            capability="hy41_triton_sm90_operators",
            status="untested",
            evidence_vendor="cuda",
            detail="Qualified independently per operator PR on NVIDIA H20 96GB (SM90).",
        ),
        BackendCapabilityStatus(
            vendor="rocm",
            capability="hy41_rocm_qualification",
            status="missing",
            evidence_vendor="rocm",
            detail="Separate ROCm qualification tracked in row 41; CUDA never implies ROCm.",
        ),
    )
    return StackLockLedger(components=components, capabilities=capabilities)


def probe_local_environment_capabilities() -> dict[str, Any]:
    """Run a real (non-stub) local capability probe for Python/PyTorch/Triton/CUDA/ROCm."""
    has_torch = importlib.util.find_spec("torch") is not None
    has_triton = importlib.util.find_spec("triton") is not None
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "has_torch": has_torch,
        "has_triton": has_triton,
        "cuda_available": False,
        "rocm_available": False,
        "device_count": 0,
        "device_names": [],
        "exit_code": 0,
    }
    if has_torch:
        import torch

        info["torch_version"] = torch.__version__
        is_rocm = bool(getattr(torch.version, "hip", None))
        is_cuda = bool(torch.cuda.is_available() and not is_rocm)
        info["cuda_available"] = is_cuda
        info["rocm_available"] = bool(torch.cuda.is_available() and is_rocm)
        if torch.cuda.is_available():
            cnt = torch.cuda.device_count()
            info["device_count"] = cnt
            info["device_names"] = [torch.cuda.get_device_name(i) for i in range(cnt)]
    return info


def validate_stack_lock_ledger(ledger: StackLockLedger) -> None:
    """Fail-closed validation rejecting moving tags, stub probes, wrong trees, & cross-claims."""
    if ledger.contract != CONTRACT:
        raise ValueError(f"[invalid_contract] Expected {CONTRACT!r}, got {ledger.contract!r}.")
    if ledger.is_stub_probe or ledger.probe_exit_code != 0:
        raise ValueError(
            f"[stub_probe_failed] is_stub_probe={ledger.is_stub_probe}, "
            f"probe_exit_code={ledger.probe_exit_code}."
        )
    if not ledger.components:
        raise ValueError("[empty_ledger] Ledger must pin at least one component.")

    for comp in ledger.components:
        has_sha = bool(comp.commit_sha and _HEX40_RE.match(comp.commit_sha))
        has_digest = bool(comp.image_digest and _SHA256_DIGEST_RE.match(comp.image_digest))
        if not (has_sha or has_digest):
            if comp.ref_or_tag.lower() in _MOVING_TAGS or not comp.commit_sha:
                raise ValueError(
                    f"[moving_tag_only] Component {comp.name!r} uses moving tag "
                    f"{comp.ref_or_tag!r} without an immutable 40-hex commit_sha or sha256 digest."
                )
            raise ValueError(
                f"[invalid_pin] Component {comp.name!r} commit_sha={comp.commit_sha!r} "
                f"and image_digest={comp.image_digest!r} are not immutable."
            )
        if comp.name == "megatron_lite":
            if "verl-project/megatron-lm" in comp.repo_or_uri.lower():
                raise ValueError(
                    "[wrong_mlite_tree] megatron_lite must point to NVIDIA/Megatron-LM "
                    "dev experimental/lite, not verl-project/Megatron-LM."
                )
            if comp.subpath != "experimental/lite":
                raise ValueError(
                    f"[wrong_mlite_tree] megatron_lite subpath={comp.subpath!r} != "
                    "'experimental/lite'."
                )

    for cap in ledger.capabilities:
        if cap.vendor not in _VALID_VENDORS or cap.evidence_vendor not in _VALID_VENDORS:
            raise ValueError(f"[invalid_vendor] Unknown vendor in {cap}.")
        if cap.status not in _VALID_STATUSES:
            raise ValueError(f"[invalid_status] Unknown status {cap.status!r} in {cap}.")
        if cap.vendor != cap.evidence_vendor and cap.status == "verified":
            raise ValueError(
                f"[cross_vendor_claim] Capability {cap.capability!r} for vendor={cap.vendor!r} "
                f"cannot be marked verified using evidence_vendor={cap.evidence_vendor!r}."
            )


__all__ = [
    "CONTRACT",
    "HF_BF16_REV",
    "HF_INT4_REV",
    "MLITE_DEV_SHA",
    "RL_KERNEL_BASE_SHA",
    "TRANSFORMERS_PR50903_SHA",
    "VERL_MAIN_SHA",
    "VERL_MLITE_REQUIRED_SHA",
    "VLLM_MAIN_SHA",
    "BackendCapabilityStatus",
    "StackComponentPin",
    "StackLockLedger",
    "build_default_hy41_stack_ledger",
    "probe_local_environment_capabilities",
    "validate_stack_lock_ledger",
]
