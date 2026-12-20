# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-26 router contract against the pinned Qwen4 config (CPU)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import torch

from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT
from rl_engine.reference.moe import (
    QWEN4_NORM_TOPK_PROB,
    QWEN4_NUM_EXPERTS,
    QWEN4_ROUTED_SCALING_FACTOR,
    QWEN4_ROUTER_LOGITS_DTYPE,
    QWEN4_TOP_K,
    VLLM_TOPK_SOFTMAX_COMMIT,
    check_qwen4_router_logits,
)

_CONFIG = Path(__file__).resolve().parents[2] / "models" / "qwen4" / "fixtures" / "config.json"


def _text_config() -> dict:
    return json.loads(_CONFIG.read_text())["text_config"]


def test_shape_matches_the_pinned_fingerprint():
    assert QWEN4_NUM_EXPERTS == OFFICIAL_FINGERPRINT["num_experts"]
    assert QWEN4_TOP_K == OFFICIAL_FINGERPRINT["num_experts_per_tok"]
    text = _text_config()
    assert (text["num_experts"], text["num_experts_per_tok"]) == (QWEN4_NUM_EXPERTS, QWEN4_TOP_K)


def test_routing_flags_come_from_class_defaults():
    # Neither key is serialized, so vLLM and transformers fall back to the
    # config class default (renormalize on, no routed scaling).
    text = _text_config()
    assert "norm_topk_prob" not in text
    assert "routed_scaling_factor" not in text
    assert QWEN4_NORM_TOPK_PROB is True
    assert QWEN4_ROUTED_SCALING_FACTOR == 1.0


def test_transformers_default_norm_topk_prob():
    try:
        module = importlib.import_module("transformers.models.qwen4_moe.configuration_qwen4_moe")
    except ImportError:
        pytest.skip("transformers without qwen4_moe")
    assert module.Qwen4MoeTextConfig().norm_topk_prob is QWEN4_NORM_TOPK_PROB


def test_logits_dtype_is_bf16():
    assert QWEN4_ROUTER_LOGITS_DTYPE is torch.bfloat16
    check_qwen4_router_logits(torch.zeros(3, QWEN4_NUM_EXPERTS, dtype=torch.bfloat16))
    check_qwen4_router_logits(torch.zeros(0, QWEN4_NUM_EXPERTS, dtype=torch.bfloat16))


def test_strict_check_rejects_other_logits():
    with pytest.raises(TypeError):
        check_qwen4_router_logits(torch.zeros(3, QWEN4_NUM_EXPERTS, dtype=torch.float32))
    with pytest.raises(ValueError):
        check_qwen4_router_logits(torch.zeros(3, 128, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        check_qwen4_router_logits(torch.zeros(QWEN4_NUM_EXPERTS, dtype=torch.bfloat16))


def test_vllm_commit_is_a_full_sha():
    assert len(VLLM_TOPK_SOFTMAX_COMMIT) == 40
    int(VLLM_TOPK_SOFTMAX_COMMIT, 16)
