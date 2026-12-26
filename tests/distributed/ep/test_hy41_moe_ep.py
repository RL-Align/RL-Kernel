# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash expert parallelism (RFC #1408 slice 30a) with 512 experts, Top-16, latent 1536.

CPU only, REFERENCE experts with a reduced FFN. EP1-EP32 run on the threaded transport, which
fills receive buffers in shuffled order; EP2 and EP4 also run on real gloo processes. Real
NCCL ranks: ``scripts/check_hy41_moe_ep.py``.
"""

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.ep import EpExchangeError, EpPlacement
from rl_engine.kernels.ops.pytorch.moe.hy41_route_plan import build_plan, slot_fanin
from rl_engine.kernels.ops.pytorch.moe.k31_combine import ep_rank_combine
from rl_engine.models.hy41_flash import moe_ep as M
from rl_engine.models.hy41_flash.reference_experts import Hy41ReferenceExperts
from tests.distributed.ep.test_ep_exchange import ThreadTransport, run_ranks

pytestmark = pytest.mark.unit

E, K, LATENT, FFN = 512, 16, 1536, 8


@pytest.fixture(scope="module", autouse=True)
def few_threads():
    """Up to 32 rank threads each start their own torch thread pool; on a many-core machine
    that is slow enough to trip the 30 s deadlock check in ``run_ranks``."""
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def experts():
    return Hy41ReferenceExperts.synthesize(range(E), latent=LATENT, ffn=FFN, seed=3, device="cpu")


def make_inputs(total, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(total, LATENT, generator=g).bfloat16()
    scores = torch.rand(total, E, generator=g)
    top, ids = scores.topk(K, dim=1)
    weights = top / top.sum(1, keepdim=True) * 3.998
    dout = torch.randn(total, LATENT, generator=g)
    return x, ids, weights, dout


def split(total, ep):
    """Uneven, with an empty rank in the middle."""
    if ep == 1:
        return [total]
    sizes = [total // ep] * ep
    sizes[0] += total - sum(sizes) + sizes[ep // 2]
    sizes[ep // 2] = 0
    return sizes


def layer(placement, experts, rank, transport, **kwargs):
    held = experts.subset(placement.local_expert_ids(rank).tolist())
    return M.Hy41LatentMoEEP(placement, held, model_version="m", transport=transport, **kwargs)


def run_ep(ep, experts, inputs, placement=None, sizes=None, **kwargs):
    placement = placement or M.contiguous_placement(ep)
    parts = list(zip(*(t.split(sizes or split(t.shape[0], ep)) for t in inputs), strict=True))

    def body(rank, transport):
        x, ids, weights, dout = parts[rank]
        moe = layer(placement, experts, rank, transport, **kwargs)
        out, ctx = moe.forward(x, ids, weights, run_id="step0")
        dx, dweights = moe.backward(dout, ctx)
        return out, dx, dweights, ctx

    results = run_ranks(ep, body, seed=ep)
    for result in results:
        if isinstance(result, Exception):
            raise result
    return results


def assert_same(got, want):
    for name, a, b in zip(("out", "dx", "dweights"), got, want, strict=True):
        assert a.dtype == b.dtype == torch.float32 and a.shape == b.shape, name
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), name


def gather(results):
    return [torch.cat([r[i] for r in results]) for i in range(3)]


# --------------------------------------------------------------------------- positive


@pytest.mark.parametrize("ep", M.SUPPORTED_EP_SIZES)
def test_output_gradients_and_row_order_equal_ep1(ep, experts):
    inputs = make_inputs(37)
    x, ids, weights, dout = inputs
    results = run_ep(ep, experts, inputs)
    assert_same(gather(results), M.hy41_moe_ep1(x, ids, weights, experts, dout))

    # Every owner computes its slice of the EP1 plan, in the EP1 order.
    plan = build_plan(ids)
    begins = torch.tensor([0, *split(37, ep)]).cumsum(0)
    per = E // ep
    for rank, (*_, ctx) in enumerate(results):
        expert, source, token, slot = ctx.owner_rows()
        lo, hi = plan.expert_offsets[[rank * per, (rank + 1) * per]].tolist()
        assert torch.equal((begins[source] + token) * K + slot, plan.perm[lo:hi])
        assert torch.equal(expert, ids.reshape(-1)[plan.perm[lo:hi]])


def test_result_does_not_depend_on_the_token_split_or_the_map(experts):
    inputs = make_inputs(12, seed=5)
    want = M.hy41_moe_ep1(*inputs[:3], experts, inputs[3])
    for sizes in ([12, 0, 0, 0], [0, 0, 0, 12], [1, 5, 4, 2]):
        assert_same(gather(run_ep(4, experts, inputs, sizes=sizes)), want)
    striped = M.placement_from_rank_experts([range(r, E, 4) for r in range(4)])
    assert_same(gather(run_ep(4, experts, inputs, placement=striped, strict=False)), want)


def test_zero_token_batch(experts):
    results = run_ep(4, experts, make_inputs(0))
    for out, dx, dweights, _ in results:
        assert out.shape == dx.shape == (0, LATENT) and dweights.shape == (0, K)
        assert out.dtype == dx.dtype == dweights.dtype == torch.float32


def test_owner_without_rows(experts):
    x, _, weights, dout = make_inputs(6)
    ids = torch.arange(K).repeat(6, 1)  # rank 0 owns them all
    results = run_ep(4, experts, (x, ids, weights, dout))
    assert [r[3].route.recv.num_rows for r in results] == [6 * K, 0, 0, 0]
    assert_same(gather(results), M.hy41_moe_ep1(x, ids, weights, experts, dout))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _process(rank, world, port, out_dir):
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=120),
    )
    try:
        placement = M.contiguous_placement(world)
        held = Hy41ReferenceExperts.synthesize(
            placement.local_expert_ids(rank).tolist(), latent=LATENT, ffn=FFN, seed=3, device="cpu"
        )
        moe = M.Hy41LatentMoEEP(placement, held, model_version="m")
        saved = {}
        for total in (21, 0):
            sizes = split(total, world)
            x, ids, weights, dout = (t.split(sizes)[rank] for t in make_inputs(total))
            out, ctx = moe.forward(x, ids, weights, run_id="step0")
            saved[total] = (out, *moe.backward(dout, ctx))
        wrong = M.placement_from_rank_experts([range(r, E, world) for r in range(world)])
        try:
            M.check_group_ownership(
                moe.transport, wrong if rank == 1 else placement, held.expert_ids
            )
            saved["code"] = None
        except M.Hy41EPError as exc:
            saved["code"] = exc.code
        torch.save(saved, f"{out_dir}/{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_gloo_processes_equal_ep1(world, experts, tmp_path):
    mp.spawn(_process, args=(world, _free_port(), str(tmp_path)), nprocs=world, join=True)
    ranks = [torch.load(tmp_path / f"{r}.pt") for r in range(world)]
    x, ids, weights, dout = make_inputs(21)
    want = M.hy41_moe_ep1(x, ids, weights, experts, dout)
    assert_same(gather([r[21] for r in ranks]), want)
    assert all(part.shape[0] == 0 for r in ranks for part in r[0])
    assert [r["code"] for r in ranks] == ["ownership_mismatch"] * world


# --------------------------------------------------------------------------- ownership


def test_placement_needs_exactly_one_owner_per_expert():
    blocks = [list(range(0, 256)), list(range(256, 512))]
    assert (
        M.placement_from_rank_experts(blocks).fingerprint == M.contiguous_placement(2).fingerprint
    )
    for code, claims in {
        "missing_owner": [blocks[0][1:], blocks[1]],
        "duplicate_owner": [blocks[0], [0, *blocks[1]]],
        "invalid_expert_id": [blocks[0], [*blocks[1], 512]],
        "unsupported_ep_size": [blocks[0], blocks[1], []],
    }.items():
        with pytest.raises(M.Hy41EPError) as err:
            M.placement_from_rank_experts(claims)
        assert err.value.code == code


@pytest.mark.parametrize(
    "code",
    [
        "missing_owner",
        "duplicate_owner",
        "holder_is_not_owner",
        "ownership_mismatch",
        "ep_size_mismatch",
        "invalid_map",
    ],
)
def test_one_rank_with_wrong_ownership_fails_every_rank(code):
    good = M.contiguous_placement(4)

    def body(rank, transport):
        placement, held = good, good.local_expert_ids(rank).tolist()
        if code == "holder_is_not_owner" and rank in (1, 2):
            held = good.local_expert_ids(3 - rank).tolist()
        elif rank == 2 and code == "missing_owner":
            held = held[1:]
        elif rank == 2 and code == "duplicate_owner":
            held = [0, *held]
        elif rank == 2 and code == "ownership_mismatch":
            placement = M.placement_from_rank_experts([range(r, E, 4) for r in range(4)])
        elif rank == 2 and code == "ep_size_mismatch":
            placement = M.contiguous_placement(2)
        elif rank == 2 and code == "invalid_map":
            placement = EpPlacement.from_owners([0, 1, 2, 3], 4)
        M.check_group_ownership(transport, placement, held)

    assert [getattr(r, "code", r) for r in run_ranks(4, body)] == [code] * 4


# --------------------------------------------------------------------------- bad input


def run_bad(experts, ep=4, make=None, **kwargs):
    """Forward on every rank; ``make(rank, inputs, moe, transport)`` breaks something."""
    inputs = make_inputs(4)

    def body(rank, transport):
        moe = layer(M.contiguous_placement(ep), experts, rank, transport, **kwargs)
        x, ids, weights, _ = make(rank, inputs, moe, transport) or inputs
        return moe.forward(x, ids, weights, run_id="r")

    return run_ranks(ep, body)


@pytest.mark.parametrize("problem", ["duplicate", "missing", "top4", "weights", "dtype"])
def test_bad_router_output_on_one_rank_fails_every_rank(problem, experts):
    def make(rank, inputs, moe, transport):
        if rank != 1:
            return None
        x, ids, weights, dout = inputs
        ids = ids.clone()
        if problem == "duplicate":
            ids[2, 9] = ids[2, 3]
        elif problem == "missing":
            ids[2, 9] = -1
        elif problem == "top4":
            ids, weights = ids[:, :4], weights[:, :4]
        elif problem == "weights":
            weights = weights[:, :-1]
        else:
            x = x.float()
        return x, ids, weights, dout

    results = run_bad(experts, make=make)
    assert isinstance(results[1], ValueError)
    for rank in (0, 2, 3):
        assert isinstance(results[rank], EpExchangeError) and "ranks [1]" in str(results[rank])


def _tamper(transport, when, change):
    """Apply ``change`` to the received rows of the all-to-all calls ``when`` accepts."""
    original = transport.all_to_all

    def all_to_all(output, send, recv_counts, send_counts):
        original(output, send, recv_counts, send_counts)
        if when(output):
            change(output)

    transport.all_to_all = all_to_all


def test_duplicate_slot_on_the_wire_is_refused(experts):
    def make(rank, inputs, moe, transport):
        if rank == 2:
            _tamper(
                transport,
                lambda out: out.dim() == 2 and out.dtype == torch.int64,
                lambda out: out[1].copy_(out[0]),
            )

    results = run_bad(experts, make=make)
    assert all(isinstance(r, EpExchangeError) for r in results)
    assert "duplicate token/slot" in str(results[2])


def test_rows_reordered_on_the_return_trip_are_refused(experts):
    def make(rank, inputs, moe, transport):
        if rank != 0:
            return
        armed = []
        forward = moe.experts.forward

        def arm(rows):
            armed.append(True)
            return forward(rows)

        moe.experts.forward = arm
        _tamper(
            transport,
            lambda out: armed and out.dim() == 2,
            lambda out: out[:2].copy_(out[:2].flip(0)),
        )

    results = run_bad(experts, make=make)
    assert all(isinstance(r, EpExchangeError) for r in results)
    assert "differs from the send plan" in str(results[0])


def test_token_major_rows_are_refused():
    offsets = torch.tensor([0, 2, 4])
    M._require_expert_major(torch.tensor([0, 0, 1, 1]), offsets)
    with pytest.raises(M.Hy41EPError) as err:
        M._require_expert_major(torch.tensor([0, 1, 0, 1]), offsets)
    assert err.value.code == "rows_not_expert_major"


def test_expert_failure_reaches_every_rank(experts):
    def make(rank, inputs, moe, transport):
        if rank == 3:
            moe.experts.forward = lambda rows: (rows.x[1:], None)

    results = run_bad(experts, make=make)
    assert results[3].code == "bad_expert_output"
    assert all("ranks [3]" in str(results[r]) for r in (0, 1, 2))


def test_context_is_used_once(experts):
    x, ids, weights, dout = make_inputs(3)

    def body(rank, transport: ThreadTransport):
        moe = layer(M.contiguous_placement(2), experts, rank, transport)
        _, ctx = moe.forward(x, ids, weights, run_id="r")
        moe.backward(dout, ctx)
        moe.backward(dout, ctx)

    assert all("stale_context" in str(r) for r in run_ranks(2, body))


# --------------------------------------------------------------------------- order controls


def test_reordered_fan_in_changes_fp32_and_the_bf16_cast_hides_it(experts):
    x, ids, weights, dout = make_inputs(37)
    plan = build_plan(ids)
    rows = M.Hy41ExpertRows(x[plan.token], weights.reshape(-1)[plan.perm], plan.expert_offsets)
    y, state = experts.forward(rows)
    dx, _ = experts.backward(state, dout[plan.token])
    for value in (y, dx):
        strict = slot_fanin(value, plan.inv)
        by_expert = slot_fanin(value, plan.inv.gather(1, ids.argsort(dim=1)))
        fp32 = int((strict != by_expert).sum())
        bf16 = int((strict.bfloat16() != by_expert.bfloat16()).sum())
        assert fp32 > 0 and bf16 < fp32

        # Summing per rank first, as a reduce over EP ranks would, depends on the EP size.
        ep2, ep4 = (ep_rank_combine(value, plan.inv, ids, E // ep) for ep in (2, 4))
        assert not torch.equal(ep2, strict) and not torch.equal(ep2, ep4)
    # The FP32 gradient rows are the sensitive half: most sums change, almost no cast does.
    assert fp32 > strict.numel() // 4 and bf16 < fp32 // 100
