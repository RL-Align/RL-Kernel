# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Topology, simulation oracle and autograd anchor tests for Ulysses SP."""

from __future__ import annotations

import pytest
import torch

from rl_engine.distributed.algorithms.ulysses_sp import (
    UlyssesRoleObservation,
    UlyssesSPError,
    UlyssesSPTopology,
    simulate_all_to_all_single,
    simulate_head_to_seq_sharded,
    simulate_seq_to_head_sharded,
    ulysses_backward_anchor,
    ulysses_head_to_seq_sharded,
    ulysses_seq_to_head_sharded,
)

pytestmark = pytest.mark.ws2


def test_topology_invariants_and_ranges():
    topo = UlyssesSPTopology(4, 1, (0, 3, 5, 2))
    assert topo.total_tokens == 10
    assert topo.local_tokens == 3
    assert topo.token_range() == (0, 3)
    assert topo.token_range(2) == (3, 8)
    assert topo.cross_rank_dict() == {
        "sp_size": 4,
        "shard_lengths": [0, 3, 5, 2],
        "total_tokens": 10,
    }
    assert topo.to_dict()["token_range"] == [0, 3]
    assert topo.local_heads(16) == 4
    assert topo.head_range(16, 2) == (8, 4)
    assert UlyssesSPTopology.equal(2, 6, sp_rank=1).shard_lengths == (3, 3)
    for args in ((0, 0, (1,)), (2, 2, (1, 1)), (2, 0, (1,)), (2, 0, (0, 0)), (2, 0, (1, -1))):
        with pytest.raises(UlyssesSPError):
            UlyssesSPTopology(*args)
    with pytest.raises(UlyssesSPError):
        UlyssesSPTopology(True, 0, (1,))
    with pytest.raises(UlyssesSPError):
        topo.token_range(True)
    with pytest.raises(UlyssesSPError):
        topo.head_range(15)
    with pytest.raises(UlyssesSPError):
        topo.head_range(16, rank=True)
    with pytest.raises(UlyssesSPError):
        UlyssesSPTopology.equal(2, 3)


def test_simulation_direct_index_math_p4():
    topo = UlyssesSPTopology(4, 0, (1, 0, 2, 2))
    # Distinct values per rank/token/head/dim.
    per_rank = []
    for r, length in enumerate(topo.shard_lengths):
        t = torch.arange(length * 4 * 3, dtype=torch.float32).reshape(length, 4, 3)
        t = t + r * 1000
        per_rank.append(t)
    local = simulate_seq_to_head_sharded(per_rank, topo, num_heads=4)
    assert [tuple(x.shape) for x in local] == [(5, 1, 3)] * 4
    for dst in range(4):
        expected = torch.cat([per_rank[src][:, dst : dst + 1, :] for src in range(4)], dim=0)
        assert torch.equal(local[dst], expected)
    back = simulate_head_to_seq_sharded(local, topo, num_heads=4)
    for rank in range(4):
        assert torch.equal(back[rank], per_rank[rank])
    # all_to_all_single simulation matches the row-split semantics for uneven/zero shards.
    inputs = [
        torch.arange(sum([length] * 4) * 2, dtype=torch.float32).reshape(4 * length, 2)
        for length in topo.shard_lengths
    ]
    in_splits = [[length] * 4 for length in topo.shard_lengths]
    out_splits = [list(topo.shard_lengths) for _ in range(4)]
    result = simulate_all_to_all_single(inputs, in_splits, out_splits)
    assert [tuple(x.shape) for x in result] == [(5, 2)] * 4
    for dst in range(4):
        chunks = []
        for src in range(4):
            length = topo.shard_lengths[src]
            chunks.append(inputs[src][dst * length : (dst + 1) * length])
        assert torch.equal(result[dst], torch.cat(chunks, dim=0))


def test_simulation_validation_errors():
    topo = UlyssesSPTopology(2, 0, (2, 2))
    with pytest.raises(UlyssesSPError):
        simulate_seq_to_head_sharded([torch.zeros(2, 4, 2)], topo, num_heads=4)
    with pytest.raises(UlyssesSPError):
        simulate_seq_to_head_sharded(
            [torch.zeros(2, 4, 2), torch.zeros(2, 4, 2), torch.zeros(2, 4, 2)], topo, num_heads=4
        )
    with pytest.raises(UlyssesSPError):
        simulate_seq_to_head_sharded(
            [torch.zeros(2, 4, 2), torch.zeros(2, 4, 2, device="meta")], topo, num_heads=4
        )
    with pytest.raises(UlyssesSPError):
        simulate_seq_to_head_sharded(
            [torch.zeros(2, 4, 2), torch.zeros(2, 4, 3)], topo, num_heads=4
        )
    with pytest.raises(UlyssesSPError):
        simulate_all_to_all_single(
            [torch.zeros(2, 1), torch.zeros(2, 1)], [[1, 1], [1, 1]], [[1, 1]]
        )
    with pytest.raises(UlyssesSPError, match="pairwise split compatibility failed"):
        simulate_all_to_all_single(
            [torch.zeros(2, 1), torch.zeros(2, 1)], [[1, 1], [1, 1]], [[2, 0], [1, 1]]
        )
    with pytest.raises(UlyssesSPError):
        simulate_all_to_all_single(
            [torch.zeros(2, 1), torch.zeros(2, 1)], [[1, 0], [1, 1]], [[1, 1], [0, 1]]
        )


def test_p1_helpers_identity_and_input_validation():
    topo = UlyssesSPTopology.equal(1, 4)
    t = torch.arange(36, dtype=torch.float32).reshape(3, 4, 3).transpose(0, 1)  # strided
    out = ulysses_seq_to_head_sharded(t, topo)
    assert out.is_contiguous()
    assert torch.equal(out, t)
    # A lone group/transport object is ignored at P=1 without inspection.
    assert torch.equal(ulysses_seq_to_head_sharded(t, topo, group=object()), t)
    assert torch.equal(ulysses_seq_to_head_sharded(t, topo, transport=object()), t)
    with pytest.raises(UlyssesSPError):
        ulysses_seq_to_head_sharded(t, topo, group=object(), transport=object())
    out2 = ulysses_head_to_seq_sharded(out, topo)
    assert torch.equal(out2, out)
    obs = [UlyssesRoleObservation(name="r", tensor=torch.zeros(4))]
    with pytest.raises(UlyssesSPError):
        ulysses_seq_to_head_sharded(torch.zeros(4), topo)
    with pytest.raises(UlyssesSPError):
        # wrong token count relative to topology
        ulysses_seq_to_head_sharded(torch.zeros(3, 3, 3), topo)
    from rl_engine.distributed.algorithms.ulysses_sp import ulysses_seq_to_head_sharded_many

    obs_bad = [
        UlyssesRoleObservation(name="r", tensor=torch.zeros(4, 2, 2)),
        UlyssesRoleObservation(name="r", tensor=torch.zeros(4, 2, 2)),
    ]
    with pytest.raises(UlyssesSPError):
        ulysses_seq_to_head_sharded_many(obs_bad, topo)
    with pytest.raises(UlyssesSPError):
        ulysses_seq_to_head_sharded_many(
            [UlyssesRoleObservation(name="r", tensor=torch.zeros(4, 2, 2), error="bad")], topo
        )
    with pytest.raises(UlyssesSPError):
        ulysses_seq_to_head_sharded_many(
            [UlyssesRoleObservation(name="r", tensor=torch.zeros(4, 2, 2))],
            topo,
            layout_meta={"bad": object()},
        )
    del obs


def test_backward_anchor_contract_and_double_backward():
    with pytest.raises(UlyssesSPError):
        ulysses_backward_anchor(torch.zeros(2))  # type: ignore[arg-type]
    with pytest.raises(UlyssesSPError):
        ulysses_backward_anchor(1.0)  # type: ignore[arg-type]
    with pytest.raises(UlyssesSPError):
        ulysses_backward_anchor(torch.zeros(2))
    t = torch.zeros(3, 2, requires_grad=True)
    anchor = ulysses_backward_anchor(t)
    assert anchor.shape == ()
    assert anchor.item() == 0.0
    (grad,) = torch.autograd.grad(anchor, t)
    assert torch.equal(grad, torch.zeros_like(t))
    with pytest.raises(UlyssesSPError):
        torch.autograd.grad(anchor, t, create_graph=True)
    # Nonempty zero-loss seeding yields zero gradients too.
    t2 = torch.ones(2, 2, requires_grad=True)
    loss = ulysses_backward_anchor((t2 * 3).sum() * 0.0)
    with pytest.raises(UlyssesSPError):
        torch.autograd.grad(loss, t2, create_graph=True)
