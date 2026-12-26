# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Run on NVIDIA hardware before claiming the QW4-11 lookup CUDA milestone."""

import pytest
import torch

from rl_engine.kernels.ops.cuda.engram.qwen4_ple import ple_lookup_cuda

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(
        not torch.cuda.is_available() or bool(torch.version.hip), reason="NVIDIA CUDA required"
    ),
]


def same_bits(a, b):
    assert torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


@pytest.mark.parametrize(
    "tokens,heads,dim", [(0, 16, 128), (1, 16, 128), (7, 3, 13), (129, 16, 128)]
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("strided", [False, True])
def test_raw_bits_repeated_indices_tail_and_strides(tokens, heads, dim, dtype, strided):
    gen = torch.Generator().manual_seed(11)
    # Raw patterns cover NaN payloads, signed zeros and infinities without conversions.
    bits = torch.randint(-32768, 32768, (37, dim * 2), generator=gen, dtype=torch.int16)
    bits[0, :8] = torch.tensor([0, -32768, 32640, -128, 32705, 32706, 1, -1], dtype=torch.int16)
    table = bits.view(torch.bfloat16).cuda()
    table = table[:, ::2] if strided else table[:, :dim].contiguous()
    table.requires_grad_()
    ids = torch.randint(0, 37, (tokens, heads * 2), generator=gen, dtype=dtype).cuda()
    ids = ids[:, ::2] if strided else ids[:, :heads].contiguous()
    if tokens:
        ids[0] = 0
    output = ple_lookup_cuda(table, ids)
    same_bits(output, table.detach()[ids.long()].flatten(1))
    assert not output.requires_grad
    if tokens:
        same_bits(output[:1], ple_lookup_cuda(table, ids[:1]))


@pytest.mark.parametrize("bad", [-1, 5])
def test_invalid_rows_are_rejected_before_launch(bad):
    with pytest.raises(ValueError, match="valid table rows"):
        ple_lookup_cuda(
            torch.zeros(5, 128, device="cuda", dtype=torch.bfloat16),
            torch.tensor([[bad]], device="cuda"),
        )


def test_nondefault_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        table = torch.arange(1280, device="cuda").reshape(10, 128).bfloat16()
        ids = torch.tensor([[9, 0, 9]], device="cuda")
        output = ple_lookup_cuda(table, ids)
        expected = table[ids].flatten(1)
    stream.synchronize()
    same_bits(output, expected)
