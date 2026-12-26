# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for RFC #924 item 61 (long_context_agentic_extensions): G1-G5 gates and memory model."""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.attention.long_context_gates import (
    GATE_FUNCTIONS,
    GATES,
    INDEX_ENTRY_BYTES,
    K31_DSA_LAYERS,
    K31_KDA_HEADS,
    K31_KDA_LAYERS,
    GateConfig,
    gate_g1_sparse_keys,
    gate_g2_scale,
    gate_g3_trajectory,
    gate_g4_pd_handoff,
    gate_g5_speculative,
    memory_model,
    summarize,
)

# --------------------------------------------------------------------------- CPU unit tests


def test_gate_registry_and_config_defaults():
    assert GATES == ("G1", "G2", "G3", "G4", "G5")
    assert set(GATE_FUNCTIONS) == set(GATES)
    cfg = GateConfig()
    assert cfg.top_k == 2048
    assert cfg.index_heads == 32
    assert cfg.index_dim == 128
    assert cfg.topk_contract().top_k == 2048
    assert cfg.kda_contract(K31_KDA_HEADS).num_heads == 96


def test_memory_model_scaling_invariants():
    m16 = memory_model(16384, q_chunk=256, key_chunk=1 << 17)
    m128 = memory_model(131072, q_chunk=256, key_chunk=1 << 17)
    m1m = memory_model(1 << 20, q_chunk=256, key_chunk=1 << 17)

    # KDA state is O(1) in context length: 96 * 128 * 128 * 4 B = 6 MiB/laye
    assert m16["kda_state_per_layer"] == 6 * 1024 * 1024
    assert m16["kda_state_total"] == m128["kda_state_total"] == m1m["kda_state_total"]
    assert m1m["kda_state_total"] == 6 * 1024 * 1024 * K31_KDA_LAYERS

    # Index cache scales strictly linearly: 132 B/tok/layer * 24 DSA layers
    assert m16["index_cache_per_layer"] == 16384 * INDEX_ENTRY_BYTES
    assert m1m["index_cache_total"] == (1 << 20) * INDEX_ENTRY_BYTES * K31_DSA_LAYERS
    assert m128["index_cache_total"] == 8 * m16["index_cache_total"]

    # Streaming score tile is capped at q_chunk * key_chunk * 4 regardless of context
    assert m128["score_tile_streaming"] == m1m["score_tile_streaming"] == 256 * (1 << 17) * 4
    assert m1m["score_tile_oneshot"] == 256 * (1 << 20) * 4
    assert m1m["score_tile_streaming"] < m1m["score_tile_oneshot"]


def test_summarize_extracts_pass_checks_and_controls():
    fake = {
        "G1": {
            "pass": True,
            "checks": {"a": True},
            "negative_control": {"detected": True},
        },
        "meta": {"device": "cpu"},
    }
    s = summarize(fake)
    assert list(s) == ["G1"]
    assert s["G1"] == {
        "pass": True,
        "checks": {"a": True},
        "negative_control_detected": True,
    }


# --------------------------------------------------------------------------- CUDA gate tests


def _cuda_ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import deep_gemm  # noqa: F401

        import rl_engine._C as ext
    except ImportError:
        return False
    return (
        hasattr(ext, "stable_topk_per_row_out")
        and hasattr(ext, "stable_topk_merge_step_out")
        and hasattr(ext, "kda_recurrent_fwd")
        and hasattr(ext, "topk_divergence_out")
    )


cuda_only = pytest.mark.skipif(
    not _cuda_ready(),
    reason="CUDA SM90 with deep_gemm + stable_topk_merge + kda + topk_divergence required",
)


@cuda_only
@pytest.mark.ws1
@pytest.mark.cuda_only
def test_gate_g1_sparse_keys_passes_and_detects_torch_topk():
    res = gate_g1_sparse_keys(
        histories=(2048, 2049, 4096, 16384),
        rows=4,
        key_chunk=4096,
        require_1m=False,
    )
    assert res["pass"] is True, res["checks"]
    assert res["negative_control"]["detected"] is True
    assert res["negative_control"]["first_divergence"] is not None


@cuda_only
@pytest.mark.ws1
@pytest.mark.cuda_only
def test_gate_g2_scale_reduced_checks():
    res = gate_g2_scale(
        contexts=(4096, 16384),
        q_chunk=64,
        key_chunk=4096,
        kda_prefill_tokens=2048,
        kda_max_seconds=30.0,
        reps=2,
    )
    assert all(res["checks"].values()), res["checks"]
    assert len(res["contexts"]) == 2
    for entry in res["contexts"]:
        assert entry["select_decode"]["chunked_equals_oneshot"] is True
        assert entry["prefill_chunk"]["chunked_equals_oneshot"] is True
        assert entry["prefill_chunk"]["streaming_equals_oneshot"] is True


@cuda_only
@pytest.mark.ws1
@pytest.mark.cuda_only
def test_gate_g3_trajectory_passes_and_detects_fp16_state():
    segs = (("prefill", 2100), ("decode", 8), ("prefill", 250), ("decode", 8))
    res = gate_g3_trajectory(segments=segs)
    assert res["pass"] is True, (res["checks"], res["negative_control"])
    assert res["negative_control"]["detected"] is True
    assert len(res["turns"]) == len(segs)


@cuda_only
@pytest.mark.ws1
@pytest.mark.cuda_only
def test_gate_g4_pd_handoff_passes_and_detects_controls():
    res = gate_g4_pd_handoff(prompt=2200, decode=8, handoffs=(1024, 1537))
    assert res["pass"] is True, (res["checks"], res["negative_control"])
    assert res["negative_control"]["detected"] is True
    assert res["negative_control"]["controls"]["bf16_state"]["detected"] is True
    assert res["negative_control"]["controls"]["drop_page"]["detected"] is True


@cuda_only
@pytest.mark.ws1
@pytest.mark.cuda_only
def test_gate_g5_speculative_passes_and_detects_controls():
    res = gate_g5_speculative(prefixes=(2046, 2200), draft_lengths=(1, 2, 4), continue_tokens=4)
    assert res["pass"] is True, (res["checks"], res["negative_control"])
    assert res["negative_control"]["detected"] is True
    assert res["negative_control"]["controls"]["triton_verify"]["detected"] is True
    assert res["negative_control"]["controls"]["torch_topk_verify"]["detected"] is True


@pytest.mark.parametrize("n, chunk", [(3, 0), (8, -1), (-1, 2)])
def test_chunk_rejection(n, chunk):
    from rl_engine.ops.attention.long_context_gates import Engine

    with pytest.raises(ValueError, match="positive chunk"):
        Engine.prefill_chunked(Engine.__new__(Engine), 0, n, chunk)
