# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU unit tests for Hy4.1-flash stack-lock ledger & capability probe (RFC #1408 row 04)."""

from __future__ import annotations

import dataclasses

import pytest

from rl_engine.models.hy41_flash.stack_lock_probe import (
    CONTRACT,
    BackendCapabilityStatus,
    StackComponentPin,
    build_default_hy41_stack_ledger,
    probe_local_environment_capabilities,
    validate_stack_lock_ledger,
)


def test_default_ledger_valid_and_digest_deterministic() -> None:
    ledger = build_default_hy41_stack_ledger()
    validate_stack_lock_ledger(ledger)
    assert ledger.contract == CONTRACT
    assert len(ledger.sha256_digest()) == 64
    assert build_default_hy41_stack_ledger().sha256_digest() == ledger.sha256_digest()


def test_real_probe_returns_exit_zero() -> None:
    info = probe_local_environment_capabilities()
    assert info["exit_code"] == 0
    assert isinstance(info["has_torch"], bool)
    assert isinstance(info["cuda_available"], bool)
    assert isinstance(info["rocm_available"], bool)
    # Never claim both CUDA and ROCm simultaneously.
    assert not (info["cuda_available"] and info["rocm_available"])


def test_rejects_moving_tag_stub_probe_wrong_mlite_and_cross_vendor() -> None:
    ledger = build_default_hy41_stack_ledger()

    # Moving tag only.
    moving = StackComponentPin("vllm", "https://github.com/vllm-project/vllm", "hy41-flash")
    with pytest.raises(ValueError, match=r"\[moving_tag_only\]"):
        validate_stack_lock_ledger(dataclasses.replace(ledger, components=(moving,)))

    # Stub probe / non-zero exit.
    with pytest.raises(ValueError, match=r"\[stub_probe_failed\]"):
        validate_stack_lock_ledger(dataclasses.replace(ledger, probe_exit_code=1))
    with pytest.raises(ValueError, match=r"\[stub_probe_failed\]"):
        validate_stack_lock_ledger(dataclasses.replace(ledger, is_stub_probe=True))

    # Wrong Megatron-LM tree.
    bad_mlite = StackComponentPin(
        name="megatron_lite",
        repo_or_uri="https://github.com/verl-project/Megatron-LM",
        ref_or_tag="main",
        commit_sha="a" * 40,
        subpath="experimental/lite",
    )
    with pytest.raises(ValueError, match=r"\[wrong_mlite_tree\]"):
        validate_stack_lock_ledger(dataclasses.replace(ledger, components=(bad_mlite,)))

    # Cross-vendor CUDA-as-ROCm claim.
    bad_cap = BackendCapabilityStatus(
        vendor="rocm",
        capability="hy41_rocm_qualification",
        status="verified",
        evidence_vendor="cuda",
    )
    with pytest.raises(ValueError, match=r"\[cross_vendor_claim\]"):
        validate_stack_lock_ledger(dataclasses.replace(ledger, capabilities=(bad_cap,)))
