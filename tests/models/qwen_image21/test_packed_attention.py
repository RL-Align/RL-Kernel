# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.models.qwen_image21.attention import block_causal_attention
from tests.backends.cuda.packed_checks import check_packed, require_packed_core


@pytest.mark.cuda_only
@pytest.mark.parametrize(
    "segment,lengths",
    [
        ("text", (269, 337)),
        ("condition", (269, 337)),
        ("target", (1024, 1024)),
        ("target", (4096, 4096)),
    ],
)
def test_mixed(segment, lengths):
    core = require_packed_core()

    def call(batch):
        q, k, v, *prior = zip(*batch, strict=True)

        def pad(xs):
            return torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=float("nan"))

        records = []
        out = block_causal_attention(
            core,
            torch.cat(q),
            torch.cat(k),
            torch.cat(v),
            segment=segment,
            readback=lambda **fields: records.append(fields),
            lengths=tuple(map(len, q)),
            prefix_kv=(pad(prior[0]), pad(prior[1])) if prior else None,
            prefix_lengths=tuple(map(len, prior[0])) if prior else (),
        )

        (record,) = records
        assert record["operator"] == f"block_causal_attention_{segment}"
        assert record["dtype"] == torch.bfloat16
        assert record["shape"] == (32, 32, 128)
        assert "flash_attn_varlen_func" in record["kernel_id"]
        assert f"@{core.package_version}/" in record["kernel_id"]
        assert f"causal={segment == 'text'}" in record["kernel_id"]
        assert "deterministic=True" in record["kernel_id"]
        return out

    check_packed(
        call,
        heads=32,
        kv_heads=32,
        lengths=lengths,
        prefix=() if segment == "text" else (51, 93),
        causal=segment == "text",
    )


@pytest.mark.cuda_only
def test_text_condition_and_target_prefix():
    torch.manual_seed(1475)
    core = require_packed_core()
    lengths = (43, 301, 512)
    records = []
    q, k, v = [
        torch.randn(sum(lengths), 32, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    start = 0
    for segment, n in zip(("text", "condition", "target"), lengths, strict=True):
        end = start + n
        actual = block_causal_attention(
            core,
            q[start:end],
            k[start:end],
            v[start:end],
            segment=segment,
            lengths=(n,),
            prefix_kv=(k[None, :start], v[None, :start]) if start else None,
            prefix_lengths=(start,) if start else (),
            readback=lambda **fields: records.append(fields),
        )
        assert torch.isfinite(actual).all()
        start = end
    assert [r["operator"] for r in records] == [
        "block_causal_attention_text",
        "block_causal_attention_condition",
        "block_causal_attention_target",
    ]
    prefix = sum(lengths[:2])
    cached = (k[None, :prefix].clone(), v[None, :prefix].clone())
    k[:prefix].zero_()
    v[:prefix].zero_()
    replay = block_causal_attention(
        core,
        q[prefix:],
        k[prefix:],
        v[prefix:],
        segment="target",
        lengths=(lengths[-1],),
        prefix_kv=cached,
        prefix_lengths=(prefix,),
    )
    assert torch.equal(actual.view(torch.uint8), replay.view(torch.uint8))
