# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Hy4.1-flash fixture builder, key mapping, and capacity planner (RFC #1408 row 05)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from rl_engine.models.hy41_flash.fixture_builder import (
    CONTRACT,
    build_hy41_fixture,
    estimate_hy41_memory_budget,
    make_f4_spec,
    make_f12_spec,
    map_release_to_transformers_state,
    map_transformers_to_release_state,
    validate_fixture_spec,
    validate_memory_budget,
)


def test_f4_and_f12_specs_and_unmarked_shrunk_negative() -> None:
    assert CONTRACT == "hy41-fixture-builder-capacity-v1"
    f4 = make_f4_spec()
    assert f4.layer_pattern == "SSWW"
    assert f4.is_reduced is True
    f12 = make_f12_spec()
    assert f12.layer_pattern == "SSWWWSWWWSWW"
    assert f12.num_routed_experts == 512 and f12.top_k == 16

    with pytest.raises(ValueError, match=r"\[unmarked_shrunk_fixture\]"):
        validate_fixture_spec(dataclasses.replace(f4, is_reduced=False))
    with pytest.raises(ValueError, match=r"\[unmarked_shrunk_fixture\]"):
        validate_fixture_spec(dataclasses.replace(f4, shrunk_fields=("num_layers",)))


def test_reversible_key_mapping_and_logged_skips() -> None:
    torch.manual_seed(0)
    release = {
        "model.layers.1.mlp.routed_expert_down_proj": torch.randn(16, 32),
        "model.layers.1.mlp.routed_expert_up_proj": torch.randn(32, 16),
        "model.layers.0.mlp.gate_up_proj": torch.randn(48, 32),
        "model.layers.0.input_layernorm.weight": torch.ones(32),
        "visual.blocks.0.attn.qkv.weight": torch.randn(8, 8),
        "dfly.layer0.weight": torch.randn(4, 4),
    }
    hf_state, skipped = map_release_to_transformers_state(release)
    assert skipped == ["dfly.layer0.weight", "visual.blocks.0.attn.qkv.weight"]
    assert "model.layers.1.mlp.pre_expert_proj" in hf_state
    assert "model.layers.0.mlp.gate_proj" in hf_state
    assert "model.layers.0.mlp.up_proj" in hf_state

    rebuilt = map_transformers_to_release_state(hf_state)
    for k, v in release.items():
        if k not in skipped:
            assert torch.equal(rebuilt[k], v)


def test_memory_budget_and_impossible_budget_negative() -> None:
    bf16_ok = estimate_hy41_memory_budget(
        precision="bf16", num_gpus=32, hbm_per_gpu_gib=96.0, host_ram_gib=2048.0
    )
    validate_memory_budget(bf16_ok)

    int4_ok = estimate_hy41_memory_budget(
        precision="int4", num_gpus=8, hbm_per_gpu_gib=96.0, host_ram_gib=2048.0
    )
    validate_memory_budget(int4_ok)

    impossible_hbm = estimate_hy41_memory_budget(
        precision="bf16", num_gpus=1, hbm_per_gpu_gib=24.0, host_ram_gib=2048.0
    )
    with pytest.raises(ValueError, match=r"\[impossible_memory_budget\]"):
        validate_memory_budget(impossible_hbm)

    impossible_ram = estimate_hy41_memory_budget(
        precision="bf16", num_gpus=32, hbm_per_gpu_gib=96.0, host_ram_gib=64.0
    )
    with pytest.raises(ValueError, match=r"\[impossible_memory_budget\]"):
        validate_memory_budget(impossible_ram)


def test_deterministic_fixture_builder_cpu_and_cuda() -> None:
    f4 = make_f4_spec()
    fx_a = build_hy41_fixture(f4, seed=17, seq_len=12, device="cpu")
    fx_b = build_hy41_fixture(f4, seed=17, seq_len=12, device="cpu")
    assert torch.equal(fx_a["logits_ref_fp32"], fx_b["logits_ref_fp32"])
    assert torch.equal(fx_a["log_probs_ref_fp32"], fx_b["log_probs_ref_fp32"])
    assert fx_a["adapter_manifest"].sha256_digest() == fx_b["adapter_manifest"].sha256_digest()

    if torch.cuda.is_available():
        fx_cuda = build_hy41_fixture(f4, seed=17, seq_len=12, device="cuda:0")
        assert torch.equal(fx_cuda["log_probs_ref_fp32"].cpu(), fx_a["log_probs_ref_fp32"])
