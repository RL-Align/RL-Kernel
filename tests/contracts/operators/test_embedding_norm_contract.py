# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests: embedding / RMSNorm contract construction and validation."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators.embedding_norm import EmbeddingContract, RMSNormContract


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"hidden": 0, "eps": 1e-5}, "hidden"),
        ({"hidden": True, "eps": 1e-5}, "hidden"),
        ({"hidden": 8, "eps": 0.0}, "eps"),
        ({"hidden": 8, "eps": True}, "eps"),
        ({"hidden": 8, "eps": 1e-5, "cast_order": "fused"}, "cast_order"),
        (
            {
                "hidden": 8,
                "eps": 1e-5,
                "cast_order": "round_then_weight",
                "weight_dtype": torch.float32,
            },
            "round_then_weight requires",
        ),
        ({"hidden": 8, "eps": 1e-5, "act_dtype": torch.int8}, "dtype"),
        ({"hidden": 8, "eps": 1e-5, "weight_dtype": torch.int8}, "dtype"),
        ({"hidden": 8, "eps": 1e-5, "profile": "x"}, "profile"),
    ],
)
def test_rmsnorm_contract_rejects_bad_fields(kwargs, match):
    with pytest.raises(ValueError, match=match):
        RMSNormContract(**kwargs)


def test_rmsnorm_contract_validate():
    c = RMSNormContract(hidden=8, eps=1e-5)
    assert c.cast_order == "fp32_epilogue"
    x = torch.zeros(3, 8, dtype=torch.bfloat16)
    w = torch.ones(8, dtype=torch.bfloat16)
    c.validate(x, w)
    with pytest.raises(ValueError, match="hidden"):
        c.validate(torch.zeros(3, 9, dtype=torch.bfloat16), w)
    with pytest.raises(ValueError, match="x must be"):
        c.validate(x.float(), w)
    with pytest.raises(ValueError, match="weight must be \\[8\\]"):
        c.validate(x, torch.ones(9, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="weight must be torch.bfloat16"):
        c.validate(x, w.float())
    with pytest.raises(ValueError, match="weight must be on cpu"):
        c.validate(x, w.to("meta"))
    # FP32-weight (KDA o_norm style) is a fp32_epilogue-only contract.
    RMSNormContract(hidden=8, eps=1e-5, cast_order="fp32_epilogue", weight_dtype=torch.float32)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"vocab_size": 0, "hidden": 8, "padding_idx": None}, "vocab_size"),
        ({"vocab_size": 16, "hidden": 0, "padding_idx": None}, "hidden"),
        ({"vocab_size": 16, "hidden": 8, "padding_idx": None, "dtype": torch.int8}, "dtype"),
        ({"vocab_size": 16, "hidden": 8, "padding_idx": 16}, "padding_idx"),
        ({"vocab_size": 16, "hidden": 8, "padding_idx": True}, "padding_idx"),
        ({"vocab_size": 16, "hidden": 8, "padding_idx": None, "scale": 2.0}, "scale"),
        ({"vocab_size": 16, "hidden": 8, "padding_idx": None, "profile": "x"}, "profile"),
    ],
)
def test_embedding_contract_rejects_bad_fields(kwargs, match):
    with pytest.raises(ValueError, match=match):
        EmbeddingContract(**kwargs)


def test_embedding_contract_validate():
    c = EmbeddingContract(vocab_size=16, hidden=8, padding_idx=15)
    w = torch.zeros(16, 8, dtype=torch.bfloat16)
    c.validate(torch.tensor([0, 15]), w)
    c.validate(torch.tensor([0, 15], dtype=torch.int32), w)
    with pytest.raises(ValueError, match="int32/int64"):
        c.validate(torch.tensor([0.0]), w)
    for bad in ([16], [-1]):
        with pytest.raises(ValueError, match="token ids must lie"):
            c.validate(torch.tensor(bad), w)
    c.validate(torch.tensor([16]), w, check_ids=False)  # caller-guaranteed range
    with pytest.raises(ValueError, match="weight must be \\[16, 8\\]"):
        c.validate(torch.tensor([0]), torch.zeros(16, 9, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="weight must be torch.bfloat16"):
        c.validate(torch.tensor([0]), w.float())
    with pytest.raises(ValueError, match="token_ids must be on meta"):
        c.validate(torch.tensor([0]), w.to("meta"))
