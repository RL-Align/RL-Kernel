# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.models.flux3_klein.attention import packed_attention
from tests.backends.cuda.packed_checks import check_packed, require_packed_core


@pytest.mark.cuda_only
@pytest.mark.parametrize(
    "segment,lengths",
    [
        ("image", (576, 4096)),
        ("text", (43, 91)),
        ("joint", (576 + 43, 576 + 91)),
        ("joint", (4096 + 43, 4096 + 91)),
    ],
    ids=["image", "text", "joint-384", "joint-1024"],
)
def test_mixed(segment, lengths):
    core = require_packed_core()

    def call(batch):
        records = []
        out = packed_attention(
            core,
            *(torch.cat(xs) for xs in zip(*batch, strict=True)),
            segment=segment,
            readback=lambda **fields: records.append(fields),
            lengths=tuple(len(row[0]) for row in batch),
        )

        (record,) = records
        assert record["operator"] == f"{segment}_attention"
        assert record["shape"] == (24, 128)
        assert record["dtype"] == torch.bfloat16
        assert "pack_gqa=False" in record["kernel_id"]
        return out

    check_packed(call, heads=24, kv_heads=24, lengths=lengths, seed=1477)


@pytest.mark.cuda_only
def test_guidance_branches_are_isolated():
    torch.manual_seed(1477)
    core = require_packed_core()
    lengths = (576 + 43, 576 + 91)
    inputs = [
        torch.randn(sum(lengths), 24, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(3)
    ]

    def first(q, k, v):
        return packed_attention(core, q, k, v, lengths=lengths)[: lengths[0]]

    out = first(*inputs)
    for grad in torch.autograd.grad(out, inputs, torch.ones_like(out)):
        assert grad[lengths[0] :].count_nonzero() == 0
    with torch.no_grad():
        for x in inputs:
            x[lengths[0] :].neg_()
        assert torch.equal(out.view(torch.uint8), first(*inputs).view(torch.uint8))


@pytest.mark.parametrize("segment", [None, "other"])
def test_readback_requires_known_segment(segment):
    x = torch.empty(1, 24, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="segment"):
        packed_attention(
            None, x, x, x, lengths=(1,), segment=segment, readback=lambda **fields: None
        )
