# SPDX-License-Identifier: Apache-2.0
"""Topology and FP32 reduction invariants without a distributed job."""

from types import SimpleNamespace

import pytest
import torch

from rl_engine.contracts.operators.gated_attention import SM_SCALE
from rl_engine.models.muse_glimmer.kv_head_replication import KVHeadLayout


def group(tp, rank):
    return SimpleNamespace(world_size=tp, rank=rank, backend_id="torch_distributed_balanced_tree")


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_logical_head_and_replicas(tp):
    for rank in range(tp):
        layout = KVHeadLayout(group(tp, rank))
        for head in range(layout.q_heads):
            logical = (rank * layout.q_heads + head) // 16
            assert logical == layout.kv_start + head // 16
        assert list(layout.replica_ranks) == [
            r for r in range(tp) if r // layout.copies == rank // layout.copies
        ]


def test_bad_topology():
    for comm in [group(3, 0), group(4, 4), group(2, -1), SimpleNamespace(backend_id="nccl")]:
        with pytest.raises(ValueError):
            KVHeadLayout(comm)
    with pytest.raises(ValueError):
        KVHeadLayout(group(8, 0), group(2, 0))


@pytest.mark.parametrize("rank", range(8))
def test_cancellation_keeps_fp32_and_balanced_tree(rank):
    # The left pair has a residual lost by a BF16 store. The right pair
    # cancels exactly. A linear fold through 2**26 loses the residual too.
    comm = group(8, rank)
    layout = KVHeadLayout(comm)
    values = torch.tensor([1 + 2**-10, -1, 2**26, -(2**26), 5, 4, 3, 2], dtype=torch.float32)
    parts = values[:, None, None, None, None].expand(8, 2, 1, 1, 128).contiguous()
    comm.all_gather = lambda x: parts
    dk, dv = layout.finish_dkv(*parts[rank])
    exact = 2**-10 if rank < 4 else 14.0
    assert torch.equal(dv, torch.full_like(dv, exact))
    assert torch.equal(dk, torch.full_like(dk, exact * SM_SCALE))
    with pytest.raises(ValueError, match="FP32"):
        layout.finish_dkv(dk, dv)


@pytest.mark.parametrize("length", [1, 8193])
def test_replica_staging_alias_and_scale(length):
    # The collective may overwrite its staging tensor, never the caller's gradients.
    comm = group(8, 0)
    sub = group(4, 0)
    comm.group, sub.group = list(range(8)), list(range(4))
    from unittest.mock import patch

    with patch("torch.distributed.get_process_group_ranks", side_effect=lambda g: g):
        layout = KVHeadLayout(comm, sub)

    def reduce(x, *, out):
        assert x.data_ptr() == out.data_ptr()
        return out.mul_(4.0)

    sub.all_reduce = reduce
    dk = torch.linspace(-5, 5, length * 128).reshape(length, 1, 128)
    dv = dk.flip(2)
    original = dk.clone(), dv.clone()
    got = layout.finish_dkv(dk, dv)
    assert torch.equal(got[0], (original[0] * 4 * SM_SCALE).bfloat16())
    assert torch.equal(got[1], (original[1] * 4).bfloat16())
    assert torch.equal(dk, original[0]) and torch.equal(dv, original[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_stack_guards_backward_and_lifetime():
    from rl_engine.ops.attention.gated_attention import packed_attention_stack

    layout = KVHeadLayout(None)
    cu = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    opts = dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(2, 32, 128, **opts)
    k = torch.randn(2, 2, 128, **opts)
    v = torch.randn_like(k, requires_grad=True)
    g = torch.randn(2, 4096, **opts)
    with packed_attention_stack(cu, 2, layout=layout, backend="triton") as attend:
        y = attend(q, k, v, g, local=True)
        with pytest.raises(RuntimeError, match="close the attention stack"):
            torch.autograd.grad(y.sum(), q, retain_graph=True)
    torch.autograd.grad(y.sum(), q)
    with pytest.raises(RuntimeError, match="closed"):
        attend(q, k, v, g, local=True)
    with pytest.raises(ValueError, match="token count"):
        with packed_attention_stack(cu, 2, layout=layout, backend="triton") as attend:
            failed = attend(q, k, v, g, local=False)
            attend(q[:1], k[:1], v[:1], g[:1], local=False)
    with pytest.raises(RuntimeError, match="close the attention stack"):
        torch.autograd.grad(failed.sum(), q)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_local_ring_wrap_and_reject_alias():
    from rl_engine.ops.attention.local_gated_attention import LocalKVCache

    ring = LocalKVCache(device=torch.device("cuda"), backend="triton", max_append=5)
    ring.length = ring.k.size(0) * 16 - 2
    q = torch.zeros(5, 32, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.randn_like(q[:, :2].contiguous())
    v = torch.randn_like(k)
    gate = torch.zeros(5, 4096, dtype=q.dtype, device=q.device)
    with pytest.raises(ValueError, match="overlap"):
        ring.append(q, ring.k.flatten(0, 1)[:5], v, gate)
    assert not ring.v.count_nonzero()
    ring.append(q, k, v, gate)
    for buf, src in ((ring.k, k), (ring.v, v)):
        flat = buf.flatten(0, 1)
        assert torch.equal(flat[-2:], src[:2])
        assert torch.equal(flat[:3], src[2:])


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_canonical_tp_even_without_a_collective(monkeypatch, tp):
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "4")
    with pytest.raises(ValueError, match="canonical TP"):
        KVHeadLayout(None if tp == 1 else group(tp, 0))


def test_layout_lives_in_distributed_and_is_reexported():
    from rl_engine.distributed.algorithms import kv_head_layout as kvl
    from rl_engine.models.muse_glimmer import workload

    # ops imports the distributed class; the old model path must name the same object.
    assert KVHeadLayout is kvl.KVHeadLayout
    # The distributed copy of the canonical TP literal must follow the fingerprint.
    assert kvl.CANONICAL_TP == workload.CANONICAL_TP


def test_projection_lane_order_and_chunk_boundary():
    from rl_engine.models.muse_glimmer.kv_head_replication import _fold_dx

    calls = []

    def reduce(t):
        assert t.dtype == torch.bfloat16
        calls.append(tuple(t.shape))
        return t

    # The first small term disappears if the lane additions round to BF16.
    vals = (1, 2**-10, -1, 0)
    roots = [torch.full((5, 32), v, dtype=torch.bfloat16) for v in vals]
    comm = SimpleNamespace(max_size_bytes=2 * 32 * 4 * 2, all_reduce=reduce)
    result = _fold_dx(roots, comm)
    assert calls == [(4, 2, 32), (4, 2, 32), (4, 1, 32)]
    assert torch.equal(result, torch.full_like(result, 2**-10))
    assert torch.equal(result, _fold_dx(roots, None))
    # Pairwise FP32 addition loses the last term, the left fold keeps it.
    for root, value in zip(roots, (2**26, 0, -(2**26), 1), strict=True):
        root.fill_(value)
    assert torch.equal(_fold_dx(roots, None), torch.ones_like(result))


@pytest.mark.parametrize(
    "case",
    ["global", "local", "limit", "q", "k", "v", "gate", "no_q", "no_k", "no_v", "no_gate", "no_cu"],
)
def test_bad_rank_still_participates_in_header(monkeypatch, case):
    from rl_engine.distributed.algorithms import kv_head_layout as kvl
    from rl_engine.ops.attention import gated_attention as ga
    from rl_engine.ops.attention.local_gated_attention import local_gated_attention

    comm = group(8, 0)
    comm.device = torch.device("cpu")
    packets = []

    def gather(t):
        packets.append(t.clone())
        return t.repeat(8)

    comm.all_gather = gather
    monkeypatch.setattr(ga, "_check_device", lambda _: None)
    monkeypatch.setattr(kvl, "_host_header", lambda values: torch.tensor(values, dtype=torch.int64))
    args = []
    for name, shape in zip(
        ("q", "k", "v", "gate"), ((2, 4, 128), (2, 1, 128), (2, 1, 128), (2, 512)), strict=True
    ):
        count = 2 * shape[1] * 128 if len(shape) == 3 else 2 * shape[1]
        start = int(name == case)
        args.append(torch.zeros(count + start, dtype=torch.bfloat16)[start:].view(shape))
    if case in ("no_q", "no_k", "no_v", "no_gate"):
        args[("no_q", "no_k", "no_v", "no_gate").index(case)] = None
    op = local_gated_attention if case == "local" else ga.global_gated_attention
    opts = {"layer_kind": "full_attention"}
    if case == "global":
        opts = {"rope": True}
    limit = float("inf") if case == "limit" else 2
    with pytest.raises(ValueError, match="invalid or inconsistent KV"):
        op(
            *args,
            None if case == "no_cu" else torch.tensor([0, 2], dtype=torch.int32),
            limit,
            layout=KVHeadLayout(comm),
            backend="cuda",
            **opts,
        )
    assert len(packets) == 1 and packets[0].shape == (40,) and packets[0][0].item() == 0


@pytest.mark.parametrize("case", ["x", "weight", "weights", "count", "stack"])
def test_missing_input_sends_invalid_header(monkeypatch, case):
    from rl_engine.distributed.algorithms import kv_head_layout as kvl
    from rl_engine.models.muse_glimmer import kv_head_replication as kv
    from rl_engine.ops.attention.gated_attention import packed_attention_stack

    comm = group(8, 0)
    comm.device = torch.device("cpu")
    packets = []

    def gather(t):
        packets.append(t.clone())
        return t.repeat(8)

    comm.all_gather = gather
    layout = KVHeadLayout(comm)
    monkeypatch.setattr(kvl, "_host_header", lambda values: torch.tensor(values, dtype=torch.int64))
    with pytest.raises(ValueError, match="invalid or inconsistent KV"):
        if case == "stack":
            with packed_attention_stack(None, 1, layout=layout, backend="cuda"):
                pytest.fail("missing offsets accepted")
        else:
            x = None if case == "x" else torch.empty(1)
            weights = [torch.empty(1)] * 4
            if case == "weight":
                weights[1] = None
            elif case == "count":
                weights.pop()
            elif case == "weights":
                weights = None
            kv.project_qkvg(x, weights, layout=layout, backend="cuda", kv_storage="column")
    assert len(packets) == 1 and packets[0].shape == (40,) and packets[0][0].item() == 0


@pytest.mark.parametrize("name", ["k", "v"])
def test_ring_rejects_unaligned_cache_before_writes(monkeypatch, name):
    from rl_engine.ops.attention import gated_attention as ga
    from rl_engine.ops.attention.local_gated_attention import LocalKVCache

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        monkeypatch.setattr(ga, "_check_device", lambda _: None)
    ring = LocalKVCache(device=device, backend="cuda", max_append=2)
    ring.length = ring.k.shape[0] * 16 - 1
    start = ring.length
    buf = getattr(ring, name)
    setattr(ring, name, buf.new_zeros(buf.numel() + 1)[1:].view_as(buf))
    before = ring.k.clone(), ring.v.clone()
    q = buf.new_ones(2, 32, 128)
    k = buf.new_ones(2, 2, 128)
    with pytest.raises(ValueError, match="16-byte aligned"):
        ring.append(q, k, k, q.flatten(1))
    assert ring.length == start
    assert torch.equal(ring.k, before[0]) and torch.equal(ring.v, before[1])
