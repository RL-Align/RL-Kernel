# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Exercise the actual QW4-10 producer when available alongside QW4-11."""

import pytest
import torch

from rl_engine.kernels.ops.cuda.engram.qwen4_ple import ple_forward_cuda, ple_lookup_cuda
from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import (
    PLECheckpointTable,
    PLEWeights,
    lookup_rows,
    ple_forward,
)

producer = pytest.importorskip("rl_engine.models.qwen4.ple")
EOS = 248044


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and (not torch.cuda.is_available() or torch.version.hip):
        pytest.skip("NVIDIA CUDA required")
    return torch.device(request.param)


def hashes(device, base):
    layout = producer.PleHashLayout.from_config(
        vocab_size=248320,
        eos_token_id=EOS,
        ngram_vocab_size_base=base,
        ple_layer_index=0,
        device=device,
    )

    def run(tokens, offsets, prefix):
        args = [
            torch.tensor(t, device=device, dtype=torch.int64) for t in (tokens, offsets, prefix)
        ]
        return producer.ple_ngram_hash(*args, layout)

    first, second = [5, 7, EOS, 11, 13], [17, 19, 23]
    empty = [EOS, EOS]
    ids = run(first + second, [0, 5, 5, 8], [empty, empty, [29, 31]])
    assert ids.is_contiguous() and ids.dtype == torch.int64 and ids.shape == (8, 16)
    assert torch.all((ids >= layout.offsets) & (ids < layout.offsets + layout.primes))
    assert torch.equal(ids[:2], run(first[:2], [0, 2], [empty]))
    assert torch.equal(ids[2:5], run(first[2:], [0, 3], [first[:2]]))
    assert torch.equal(ids[3:5], run(first[3:], [0, 2], [empty]))
    assert torch.equal(ids[5:], run(second, [0, 3], [[29, 31]]))
    return ids, int(layout.primes.sum())


def test_released_hash_bounds(device):
    ids, rows = hashes(device, 10_000_000)
    assert rows == 160003086
    assert int(ids.max()) // 1250028 < 128


def test_producer_to_packed_ple(device):
    ids, rows = hashes(device, 101)
    rng = torch.Generator().manual_seed(92310)

    def rand(*shape):
        return (torch.randn(shape, generator=rng) * 0.1).to(device, torch.bfloat16)

    table = rand(rows, 4)
    span = (rows + 127) // 128
    storage = torch.full((128, span + 3, 4), float("nan"), dtype=table.dtype)
    for i, part in enumerate(table.cpu().split(span)):
        storage[i, : len(part)] = part
    shards = PLECheckpointTable(tuple(storage.unbind()), span, rows)
    expected = table[ids].flatten(1)
    assert torch.equal(lookup_rows(shards, ids, device=device), expected)
    if device.type == "cuda":
        assert torch.equal(ple_lookup_cuda(table, ids), expected)
    forward = ple_forward_cuda if device.type == "cuda" else ple_forward
    x = rand(8, 4, 16)
    params = (rand(64, 64), rand(16, 64), rand(4, 16), rand(4, 16), rand(4, 16), rand(4, 16, 4))
    mask = torch.tensor([True, False, True, True, True, True, True, False], device=device)

    def evaluate(source):
        return forward(x, ids, PLEWeights(source, *params), (5, 0, 3), mask=mask)

    for dense, sharded in zip(evaluate(table), evaluate(shards), strict=True):
        assert torch.equal(dense.view(torch.int16), sharded.view(torch.int16))
