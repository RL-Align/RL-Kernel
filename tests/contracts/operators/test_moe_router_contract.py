# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.contracts.operators.moe_router import MoERouterContract, MoERouterContractError


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_experts": 0, "top_k": 1},
        {"num_experts": 256, "top_k": True},
        {"num_experts": 4, "top_k": 8},
        {"num_experts": 256, "top_k": 8, "weight_formula": "softmax_selected"},
        {"num_experts": 256, "top_k": 8, "tie_break": "expert_id_descending"},
        {"num_experts": 256, "top_k": 8, "subnormal_mode": "flush"},
    ],
)
def test_rejects_unsupported_profiles(kwargs):
    with pytest.raises(MoERouterContractError):
        MoERouterContract(**kwargs)


@pytest.mark.parametrize(
    "logits",
    [
        torch.zeros(4, 256, dtype=torch.bfloat16),
        torch.zeros(4, 255),
        torch.full((2, 256), float("nan")),
        torch.full((2, 256), float("inf")),
    ],
)
def test_rejects_undefined_logits(logits):
    with pytest.raises(MoERouterContractError):
        MoERouterContract(256, 8).validate_logits(logits)


@pytest.mark.parametrize(
    "expert_ids",
    [
        torch.arange(8, dtype=torch.int32).repeat(2, 1),
        torch.arange(7).repeat(2, 1),
        torch.tensor([[0, 1, 2, 3, 4, 5, 6, 256]] * 2),
        torch.tensor([[0, 1, 2, 3, 4, 5, 6, 6]] * 2),
    ],
)
def test_rejects_bad_replayed_ids(expert_ids):
    with pytest.raises(MoERouterContractError):
        MoERouterContract(256, 8).validate_expert_ids(expert_ids, num_tokens=2)
