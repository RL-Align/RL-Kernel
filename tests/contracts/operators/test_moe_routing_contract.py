# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.contracts.operators.moe_routing import MoERoutingContract


@pytest.mark.parametrize("experts,k", [(0, 1), (4, 0), (4, 5), (True, 1), (4, 1.0)])
def test_invalid_geometry(experts, k):
    with pytest.raises(ValueError):
        MoERoutingContract(experts, k)


def test_validate_logits():
    contract = MoERoutingContract(4, 2)
    contract.validate_logits(torch.zeros(3, 4))
    for bad in (
        torch.zeros(3, 5),
        torch.zeros(3, 4, dtype=torch.bfloat16),
        torch.zeros(4),
        torch.tensor([[0.0, float("nan"), 0.0, 0.0]]),
        torch.tensor([[0.0, float("inf"), 0.0, 0.0]]),
    ):
        with pytest.raises(ValueError):
            contract.validate_logits(bad)


def test_validate_ids():
    contract = MoERoutingContract(4, 2)
    contract.validate_ids(torch.tensor([[0, 3], [2, 1]], dtype=torch.int32), tokens=2)
    contract.validate_ids(torch.empty(0, 2, dtype=torch.int32))
    for ids, dtype, tokens in (
        ([[0, 3]], torch.int64, None),
        ([[0, 4]], torch.int32, None),
        ([[-1, 0]], torch.int32, None),
        ([[1, 1]], torch.int32, None),
        ([[0, 1, 2]], torch.int32, None),
        ([[0, 1]], torch.int32, 2),
    ):
        with pytest.raises(ValueError):
            contract.validate_ids(torch.tensor(ids, dtype=dtype), tokens=tokens)
