# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-35 layout, local lookup and frozen weight validation."""

from dataclasses import replace

import pytest
import torch

from rl_engine.distributed.algorithms.qwen4_ple import PLELayout, PLEParallelTable
from rl_engine.validation.distributed.qwen4_ple import verify_ple_lookup, verify_ple_placement

pytestmark = pytest.mark.unit


def test_released_layout():
    layout = PLELayout(ple_parallel_size=8, ple_fsdp_size=2)
    assert layout.logical_rows == 160_003_086
    assert layout.checkpoint_rows == 160_003_584
    assert layout.rows_per_shard == 1_250_028
    assert layout.padded_rows_per_shard == 1_250_304
    assert layout.local_shape == (156_288, 64)
    assert layout.checkpoint_slice(0) == (slice(0, 156_288), slice(0, 64))
    assert layout.checkpoint_slice(15) == (slice(1_094_016, 1_250_028), slice(64, 128))


@pytest.mark.parametrize(
    "change",
    [
        {"ple_parallel_size": 0},
        {"ple_parallel_size": 5},
        {"ple_fsdp_size": 3},
        {"ple_parallel_size": 1, "ple_fsdp_size": 2},
        {"logical_rows": True},
        {"head_dim": -1},
        {"split_ngram_parts": 7},
        {"divisor": 0},
        {"rank_table": ((1, 0), (3, 2))},
        {"rank_table": ((0, 0),)},
        {"rank_table": ((0, 2),)},
    ],
)
def test_invalid_layout(change):
    with pytest.raises(ValueError):
        replace(PLELayout(2), **change)


@pytest.fixture
def fixture():
    layout = PLELayout(1, logical_rows=19, split_ngram_parts=4, divisor=4, head_dim=3)
    bits = torch.arange(20 * 3, dtype=torch.int16).reshape(20, 3)
    bits[0, 0], bits[-2, 1] = -32768, 0x7FC2
    host = bits.view(torch.bfloat16)
    # Non-contiguous actor views, with three extra runtime rows per checkpoint part.
    physical = torch.full((4, 3, 8), float("nan"), dtype=torch.bfloat16).transpose(1, 2)
    physical[:, :5] = host.view(4, 5, 3)
    return PLEParallelTable(layout, physical.unbind()), host


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_lookup_matches_host_bits(fixture, dtype):
    table, host = fixture
    ids = torch.tensor([[0, 18], [5, 0], [4, 15], [14, 9], [10, 5]], dtype=dtype).T
    out = table.lookup(ids)
    assert out.dtype == torch.bfloat16 and not out.requires_grad
    assert torch.equal(out.view(torch.int16), host[ids].flatten(1).view(torch.int16))
    assert table.lookup(ids[:0]).shape == (0, 15)


@pytest.mark.parametrize(
    "ids",
    [
        torch.tensor([[-1]]),
        torch.tensor([[19]]),
        torch.tensor([[2**63 - 1]]),
        torch.tensor([[0.0]]),
        torch.tensor([0]),
        torch.empty((1, 0), dtype=torch.long),
    ],
)
def test_invalid_requests(fixture, ids):
    with pytest.raises(ValueError, match="indices"):
        fixture[0].lookup(ids)


def test_lookup_comparison_requires_evidence(fixture):
    table, host = fixture
    ids = torch.tensor([[0, 18]])
    with pytest.raises(ValueError, match="empty"):
        verify_ple_lookup(table, ids[:0], host[ids[:0]].flatten(1))
    rows = host[ids].flatten(1)
    for bad in (None, host[ids], rows.float(), rows.to("meta"), rows.to_sparse()):
        with pytest.raises(ValueError, match="flattened BF16"):
            verify_ple_lookup(table, ids, bad)
    rollout = host[ids].flatten(1)
    rollout[0, 0] = 0.0  # The checkpoint contains negative zero.
    with pytest.raises(ValueError, match="token 0, head 0, channel 0"):
        verify_ple_lookup(table, ids, rollout)


def test_reject_invalid_shards(fixture):
    table, _ = fixture
    first, *rest = table.shards
    for bad in (None, first[:5], first.float(), first.clone().requires_grad_(), first[:, :2]):
        with pytest.raises(ValueError, match="shards"):
            PLEParallelTable(table.layout, (bad, *rest))
    with pytest.raises(ValueError, match="shards"):
        PLEParallelTable(table.layout, tuple(rest))
    with pytest.raises(ValueError, match="group"):
        PLEParallelTable(replace(table.layout, ple_parallel_size=2), table.shards)


def test_large_ids_and_raw_bf16_payloads():
    # Expanded views stress 64-bit ID routing without allocating billions of rows.
    span = 2**31 + 1
    layout = PLELayout(1, logical_rows=2 * span, split_ngram_parts=2, divisor=1, head_dim=4)
    bits = torch.tensor([[1, 0x7F80, -128, 0x7FC2], [-1, 0, -32768, 0x7F7F]], dtype=torch.int16)
    shards = tuple(row.view(torch.bfloat16).expand(span, 4) for row in bits)
    table = PLEParallelTable(layout, shards)
    got = table.lookup(torch.tensor([[span, span - 1, 2 * span - 1, 0]]))
    assert torch.equal(got.view(torch.int16).reshape(4, 4), bits[[1, 0, 1, 0]])


def test_provenance_includes_tail_but_excludes_runtime_padding(fixture):
    table, host = fixture
    # Independent QW4-04 tensor-record digest of the four [5,3] checkpoint shards.
    expected = "0413984903e018ed895a483d67f124b923cbbb85c3bc2cbe315a9392992ede7e"
    table.shards[0][5:] = 3
    report = verify_ple_placement(
        table, host, checkpoint_revision="fixture", expected_ple_sha256=expected
    )
    assert report.ple_sha256 == expected and report.checkpoint_revision == "fixture"
    # Global ID 19 cannot be queried but still belongs to the exported checkpoint.
    table.shards[-1][4, 0] = 0
    with pytest.raises(ValueError, match="rank 0"):
        verify_ple_placement(table, host, checkpoint_revision="fixture")


def test_reject_bad_provenance(fixture):
    table, host = fixture
    for bad in (None, host.float(), host[:19], host.clone().requires_grad_(), host.flip(0)):
        with pytest.raises(ValueError):
            verify_ple_placement(table, bad, checkpoint_revision="fixture")
    with pytest.raises(ValueError):
        verify_ple_placement(table, host, checkpoint_revision=" ")
    with pytest.raises(ValueError):
        verify_ple_placement(
            table, host, checkpoint_revision="fixture", expected_ple_sha256="0" * 64
        )
