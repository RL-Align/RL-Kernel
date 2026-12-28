# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
from pathlib import Path

import pytest
import torch

from rl_engine.models.cosmos3.attention import gen_joint_attention
from tests.backends.cuda.packed_checks import check_packed, require_packed_core


def test_order_and_padding():
    class Capture:
        def forward_packed_with_lse(self, q, k, v, **kwargs):
            assert kwargs == dict(q_lengths=(2, 2), kv_lengths=(3, 4), causal=False)
            assert k[:, 0, 0].tolist() == [1, 3, 3, 1, 1, 3, 3]
            assert v[:, 0, 0].tolist() == [2, 4, 4, 2, 2, 4, 4]
            return type("Result", (), {"out": q})

    x = torch.ones(2, 2, 8, 128, dtype=torch.bfloat16)
    gen_joint_attention(Capture(), x.repeat(1, 1, 2, 1), 3 * x, 4 * x, x, 2 * x, und_lengths=(1, 2))


@pytest.mark.cuda_only
@pytest.mark.parametrize("case", [0, 1, 2, 3, None])
def test_mixed(case):
    if case is None:
        n, seed, prefix = 321, 1476, (43, 67)
    else:
        path = Path(__file__).resolve().parents[3] / "rl_engine/models/cosmos3/edge_t2i.json"
        fixture = json.loads(path.read_text())
        item = fixture["cases"][case]
        _, frames, h, w = fixture["latent_shape"]
        n = frames * (h // 2) * (w // 2)
        assert n == 256
        seed = item["seed"]
        prefix = (len(item["token_ids"]), len(fixture["negative_token_ids"]))

    core = require_packed_core(gqa=True)

    def call(batch):
        q, k, v, uk, uv = zip(*batch, strict=True)

        def pad(xs):
            return torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=float("nan"))

        records = []
        out = gen_joint_attention(
            core,
            torch.stack(q),
            torch.stack(k),
            torch.stack(v),
            pad(uk),
            pad(uv),
            readback=lambda **fields: records.append(fields),
            und_lengths=tuple(map(len, uk)),
        ).flatten(0, 1)

        (record,) = records
        assert record["operator"] == "joint_attention"
        assert record["shape"] == (16, 8, 128)
        assert "pack_gqa=True" in record["kernel_id"]
        return out

    check_packed(call, heads=16, kv_heads=8, lengths=(n, n), prefix=prefix, seed=seed)


@pytest.mark.cuda_only
def test_padded_und_has_zero_gradient():
    torch.manual_seed(1476)
    core = require_packed_core(gqa=True)

    def rand(n, h):
        return torch.randn(2, n, h, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    uk, uv = rand(67, 8), rand(67, 8)
    out = gen_joint_attention(
        core, rand(256, 16), rand(256, 8), rand(256, 8), uk, uv, und_lengths=(34, 67)
    )
    for grad in torch.autograd.grad(out, (uk, uv), torch.randn_like(out)):
        assert grad[0, 34:].count_nonzero() == 0
        assert grad[0, :34].count_nonzero() > 0
