# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash Top-16 plan and slot-ordered fan-in (RFC #1408 rows 17b, 17c).

Every contract test runs on the CPU golden and, when the extension is built, on the CUDA
kernels. ``test_cuda_*`` compare the two directly. Synthetic inputs at the released widths:
512 routed experts, Top-16, latent width 1536.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rl_engine.kernels.ops.pytorch.moe import hy41_route_plan as golden
from rl_engine.kernels.ops.pytorch.moe.k31_combine import ep_rank_combine
from rl_engine.kernels.ops.pytorch.moe.route_plan import build_plan as build_top6_plan

E, K, H = golden.NUM_EXPERTS, golden.TOP_K, 1536


def _cuda_ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return hasattr(ext, "moe_route_plan_top16") and hasattr(ext, "k31_moe_combine")


needs_cuda = pytest.mark.skipif(not _cuda_ready(), reason="CUDA rl_engine._C with the Hy4.1 plan")


@pytest.fixture(params=["golden", pytest.param("cuda", marks=needs_cuda)])
def ops(request):
    if request.param == "golden":
        return SimpleNamespace(
            device="cpu",
            build_plan=golden.build_plan,
            slot_fanin=golden.slot_fanin,
            combine=golden.combine,
            dispatch_backward=golden.dispatch_backward,
        )
    from rl_engine.kernels.ops.cuda.moe import hy41_route_plan as cuda

    return SimpleNamespace(
        device="cuda",
        build_plan=cuda.build_plan_cuda,
        slot_fanin=cuda.slot_fanin_cuda,
        combine=cuda.combine_cuda,
        dispatch_backward=cuda.dispatch_backward_cuda,
    )


def _ids(t, seed, experts=E, device="cpu"):
    """Sixteen distinct experts per token in score order, like the router."""
    g = torch.Generator().manual_seed(seed)
    return torch.rand(t, experts, generator=g).topk(K, dim=-1).indices.int().to(device)


def _randn(shape, seed, device="cpu", dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * 3).to(dtype).to(device)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _expert(rows, p_s, experts):
    """Row-local stand-in for a batch-invariant expert: elementwise, one curve per expert."""
    scale = 1.0 + experts[:, None].float() / 7.0
    return p_s[:, None] * (rows.float() * scale + 0.1 * scale)


def _plan_experts(ids, plan):
    return ids.reshape(-1).long()[plan.perm]


def _assert_plan_equal(got, want):
    for name in ("perm", "token", "inv", "expert_offsets"):
        a, b = getattr(got, name).cpu(), getattr(want, name).cpu()
        assert a.dtype == b.dtype and torch.equal(a, b), name
    for name in ("num_tokens", "num_experts", "token_base"):
        assert getattr(got, name) == getattr(want, name), name


# ------------------------------------------------------------------------------- 17b, plan


@pytest.mark.parametrize("t", [0, 1, 31, 32, 33, 257])
def test_plan_matches_a_python_sort(ops, t):
    ids = _ids(t, t)
    plan = ops.build_plan(ids.to(ops.device))
    pairs = sorted((e, i, s) for i, row in enumerate(ids.tolist()) for s, e in enumerate(row))
    assert plan.perm.tolist() == [i * K + s for _, i, s in pairs]
    assert plan.token.tolist() == [i for _, i, _ in pairs]
    row_of = {(i, s): r for r, (_, i, s) in enumerate(pairs)}
    assert plan.inv.tolist() == [[row_of[i, s] for s in range(K)] for i in range(t)]
    starts = np.searchsorted([e for e, _, _ in pairs], np.arange(E + 1))
    assert plan.expert_offsets.tolist() == starts.tolist()
    assert (plan.num_tokens, plan.num_experts, plan.rows) == (t, E, t * K)


def test_plan_with_empty_experts(ops):
    # Every token on the same sixteen experts: 496 of 512 stay empty.
    hot = torch.arange(100, 100 + K, dtype=torch.int32, device=ops.device).repeat(200, 1)
    for ids in (hot, hot.flip(1)):
        plan = ops.build_plan(ids)
        counts = plan.expert_offsets.diff().tolist()
        assert counts == [200 if 100 <= e < 100 + K else 0 for e in range(E)]
        assert (_plan_experts(ids, plan).diff() >= 0).all()


def test_plan_follows_permuted_tokens(ops):
    """Reordering the batch only relabels tokens; each expert still gets the same set."""
    ids = _ids(97, 1, device=ops.device)
    order = torch.randperm(97, generator=torch.Generator().manual_seed(2)).to(ops.device)
    base, moved = ops.build_plan(ids), ops.build_plan(ids[order])
    assert torch.equal(moved.expert_offsets, base.expert_offsets)
    original = order[moved.token] * K + moved.perm % K
    for e in range(E):
        lo, hi = base.expert_offsets[e], base.expert_offsets[e + 1]
        assert torch.equal(original[lo:hi].sort().values, base.perm[lo:hi])


def test_token_base_only_moves_the_global_keys(ops):
    ids = _ids(40, 3, device=ops.device)
    plan, shifted = ops.build_plan(ids), ops.build_plan(ids, token_base=1000)
    assert torch.equal(shifted.perm, plan.perm) and torch.equal(shifted.inv, plan.inv)
    assert torch.equal(shifted.pair_keys, plan.pair_keys + 1000 * K)


@pytest.mark.parametrize("width", [4, 6, 15, 17])
def test_plan_rejects_other_top_k(ops, width):
    ids = torch.arange(width, dtype=torch.int32, device=ops.device).repeat(8, 1)
    with pytest.raises(ValueError, match=r"\[T, 16\]"):
        ops.build_plan(ids)


def test_plan_rejects_bad_dtype(ops):
    with pytest.raises(ValueError, match="int32 or int64"):
        ops.build_plan(_ids(4, 0, device=ops.device).float())


def test_plan_rejects_duplicate_slot(ops):
    ids = _ids(64, 4, device=ops.device)
    ids[37, 11] = ids[37, 2]
    with pytest.raises(ValueError, match="duplicate slot"):
        ops.build_plan(ids)


@pytest.mark.parametrize("sentinel", [-1, E])  # Transformers skips expert id 512
def test_plan_rejects_missing_slot(ops, sentinel):
    ids = _ids(64, 5, device=ops.device)
    ids[63, 15] = sentinel
    with pytest.raises(ValueError, match="missing slot"):
        ops.build_plan(ids)


def test_top6_plan_still_rejects_top16():
    with pytest.raises(ValueError, match=r"\[T, 6\]"):
        build_top6_plan(_ids(4, 0), E)


def test_inverse_from_keys():
    plan = golden.build_plan(_ids(50, 6), token_base=300)
    assert torch.equal(golden.inverse_from_keys(plan.pair_keys, 50, token_base=300), plan.inv)
    assert golden.inverse_from_keys(plan.pair_keys[:0], 0).shape == (0, K)
    keys = plan.pair_keys
    with pytest.raises(ValueError, match="missing slot"):
        golden.inverse_from_keys(keys[1:], 50, token_base=300)
    with pytest.raises(ValueError, match="duplicate slot"):
        golden.inverse_from_keys(torch.cat([keys[1:], keys[1:2]]), 50, token_base=300)
    with pytest.raises(ValueError, match="outside this batch"):
        golden.inverse_from_keys(keys, 50, token_base=301)


# ---------------------------------------------------------------- 17c, combine and backward


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fanin_matches_a_numpy_left_fold(ops, dtype):
    plan = ops.build_plan(_ids(33, 7, device=ops.device))
    rows = _randn((33 * K, H), 8, ops.device, dtype)
    host, inv = rows.float().cpu().numpy(), plan.inv.cpu().numpy()
    acc = host[inv[:, 0]].copy()
    for s in range(1, K):
        acc = np.add(acc, host[inv[:, s]], dtype=np.float32)
    want = torch.from_numpy(acc)
    assert _same(ops.slot_fanin(rows, plan.inv).cpu(), want)
    assert _same(ops.combine(rows, plan).cpu(), want.bfloat16())


def test_fanin_copies_slot_zero(ops):
    plan = ops.build_plan(_ids(5, 9, device=ops.device))
    rows = torch.full((5 * K, H), -0.0, device=ops.device)
    # A zero-initialised accumulator would turn this into +0.
    assert _same(ops.slot_fanin(rows, plan.inv), torch.full((5, H), -0.0, device=ops.device))


def test_combine_and_backward_ignore_row_order_and_batch_split(ops):
    t = 70
    ids = _ids(t, 10, device=ops.device)
    x, w = _randn((t, H), 11, ops.device), _randn((t, K), 12, ops.device).sigmoid()
    dy = _randn((t, H), 13, ops.device)

    def block(rows_of):
        plan = ops.build_plan(ids[rows_of])
        rows, p_s = golden.dispatch(x[rows_of], w[rows_of], plan)
        experts = _plan_experts(ids[rows_of], plan)
        y = _expert(rows, p_s, experts)
        dx_rows = _expert(golden.combine_backward(dy[rows_of], plan), p_s, experts)
        dp_s = dx_rows[:, 0]
        return (
            ops.slot_fanin(y, plan.inv),
            ops.combine(y, plan),
            ops.dispatch_backward(dx_rows, plan),
            golden.weights_backward(dp_s, plan),
        ), (y, plan)

    everything = torch.arange(t, device=ops.device)
    whole, (y, plan) = block(everything)
    for sizes in ([1] * t, [32, 38], [69, 1]):
        parts = [block(part)[0] for part in everything.split(sizes)]
        for got, want in zip(map(torch.cat, zip(*parts)), whole):
            assert _same(got, want)
    order = torch.randperm(t, generator=torch.Generator().manual_seed(14)).to(ops.device)
    for got, want in zip(block(order)[0], whole):
        assert _same(got, want[order])
    # Any other row layout, reached through its keys.
    rows_at = torch.randperm(t * K, generator=torch.Generator().manual_seed(15)).to(ops.device)
    inv = golden.inverse_from_keys(plan.pair_keys[rows_at], t)
    assert _same(ops.slot_fanin(y[rows_at], inv), whole[0])


@pytest.mark.parametrize("ep", [2, 8, 32])
def test_simulated_expert_partition_keeps_the_bytes(ops, ep):
    """Uneven token split with an empty rank; rows come home in arrival order."""
    t, per = 61, E // ep
    ids = _ids(t, 16, device=ops.device)
    x, w = _randn((t, H), 17, ops.device), _randn((t, K), 18, ops.device).sigmoid()
    plan = ops.build_plan(ids)
    rows, p_s = golden.dispatch(x, w, plan)
    want = ops.slot_fanin(_expert(rows, p_s, _plan_experts(ids, plan)), plan.inv)

    sizes = [t // 2, 0] + [0] * (ep - 2)
    sizes[-1] += t - sum(sizes)
    bases = np.cumsum([0, *sizes]).tolist()
    sent = []
    for r in range(ep):
        part = slice(bases[r], bases[r + 1])
        local = ops.build_plan(ids[part], token_base=bases[r])
        lrows, lp = golden.dispatch(x[part], w[part], local)
        sent.append((lrows, lp, _plan_experts(ids[part], local), local.pair_keys))
    home: list[list] = [[] for _ in range(ep)]
    for owner in reversed(range(ep)):  # owners answer in an arbitrary order
        mine = [
            tuple(v[(experts // per) == owner] for v in (lrows, lp, experts, keys))
            for lrows, lp, experts, keys in sent
        ]
        lrows, lp, experts, keys = (torch.cat(v) for v in zip(*mine))
        order = torch.argsort(experts * (t * K) + keys)  # (expert, global token, slot)
        y, keys = _expert(lrows[order], lp[order], experts[order]), keys[order]
        for r in range(ep):
            here = (keys >= bases[r] * K) & (keys < bases[r + 1] * K)
            home[r].append((y[here], keys[here]))
    for r in range(ep):
        y, keys = (torch.cat(v) for v in zip(*home[r]))
        inv = golden.inverse_from_keys(keys, sizes[r], token_base=bases[r])
        assert _same(ops.slot_fanin(y, inv), want[bases[r] : bases[r + 1]])


def test_other_summation_orders_are_detected(ops):
    t = 64
    ids = _ids(t, 19, device=ops.device)
    plan = ops.build_plan(ids)
    rows = _randn((t * K, H), 20, ops.device)
    want = _bits(ops.slot_fanin(rows, plan.inv))

    # Dispatch (= ascending expert) order, what Transformers' index_add_ loop does.
    arrival = torch.zeros(t, H)
    for r, token in enumerate(plan.token.tolist()):
        arrival[token] += rows[r].cpu()
    by_expert = ops.slot_fanin(rows, plan.inv.gather(1, ids.long().argsort(dim=1)))
    per_rank = ep_rank_combine(rows, plan.inv, ids, E // 8)
    for other in (arrival.to(ops.device), by_expert, per_rank):
        assert (_bits(other) != want).any(dim=1).all()  # in every token
        assert torch.allclose(other, want.view(torch.float32), atol=1e-4)
    assert _same(arrival.to(ops.device), by_expert)


def test_slot_order_decides_the_sum(ops):
    plan = ops.build_plan(_ids(1, 21, device=ops.device))
    slots = torch.zeros(K, H, device=ops.device)
    slots[0], slots[1], slots[15] = 1e8, 1.0, -1e8
    rows = slots[plan.perm]
    assert ops.slot_fanin(rows, plan.inv).eq(0).all()  # 1e8 absorbs the 1
    assert ops.slot_fanin(rows, plan.inv.roll(1, dims=1)).eq(1).all()  # -1e8 + 1e8 + 1


def test_fanin_rejects_missing_or_extra_rows(ops):
    plan = ops.build_plan(_ids(9, 22, device=ops.device))
    rows = _randn((9 * K + 1, H), 23, ops.device)
    for n in (9 * K - 1, 9 * K + 1):
        with pytest.raises(ValueError, match="missing or extra slot"):
            ops.combine(rows[:n], plan)
        with pytest.raises(ValueError, match="missing or extra slot"):
            ops.dispatch_backward(rows[:n], plan)
        with pytest.raises(ValueError, match="missing or extra slot"):
            golden.weights_backward(rows[:n, 0], plan)
    for width in (6, 15):
        with pytest.raises(ValueError, match=r"\[T, 16\]"):
            ops.slot_fanin(rows[: 9 * width], plan.inv[:, :width])
    with pytest.raises(ValueError, match="inv on meta"):
        ops.slot_fanin(rows[: 9 * K], plan.inv.to("meta"))


def test_zero_tokens(ops):
    plan = ops.build_plan(_ids(0, 0, device=ops.device))
    empty = torch.empty(0, H, device=ops.device)
    assert ops.combine(empty, plan).shape == (0, H)
    assert ops.dispatch_backward(empty, plan).shape == (0, H)
    assert golden.weights_backward(empty[:, 0], plan).shape == (0, K)


def test_backward_matches_fp64_autograd():
    """The three hand-written backward steps against autograd of the same block."""
    t, hidden, experts = 12, 8, 32
    ids = _ids(t, 24, experts)
    x = _randn((t, hidden), 25).double().requires_grad_()
    w = _randn((t, K), 26).sigmoid().double().requires_grad_()
    mats = _randn((experts, hidden, hidden), 27).double()
    dy = _randn((t, hidden), 28)
    y_slots = torch.einsum("th,tshg->tsg", x, mats[ids.long()])
    ((w[..., None] * y_slots).sum(1) * dy.double()).sum().backward()

    plan = golden.build_plan(ids, experts)
    rows, p_s = golden.dispatch(x.detach().float(), w.detach(), plan)
    mat_rows = mats[_plan_experts(ids, plan)].float()
    dy_rows = golden.combine_backward(dy, plan)
    dx_rows = p_s[:, None] * torch.einsum("pg,phg->ph", dy_rows, mat_rows)
    dp_s = (dy_rows * torch.einsum("ph,phg->pg", rows, mat_rows)).sum(1)
    dx, dw = golden.dispatch_backward(dx_rows, plan), golden.weights_backward(dp_s, plan)
    torch.testing.assert_close(dx.double(), x.grad, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(dw.double(), w.grad, rtol=1e-4, atol=1e-3)


# ------------------------------------------------------------------------- CUDA = golden


@needs_cuda
@pytest.mark.parametrize("t", [0, 1, 7, 31, 32, 33, 333, 4096, 16384])
@pytest.mark.parametrize("experts", [32, 512, 1024])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_cuda_plan_equals_golden(t, experts, dtype):
    from rl_engine.kernels.ops.cuda.moe.hy41_route_plan import build_plan_cuda

    ids = _ids(t, t + experts, experts).to(dtype)
    got = build_plan_cuda(ids.cuda(), experts, token_base=5)
    _assert_plan_equal(got, golden.build_plan(ids, experts, token_base=5))


@needs_cuda
@pytest.mark.parametrize("t", [1, 257])
@pytest.mark.parametrize("hidden", [1536, 1544, 3072])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_cuda_fanin_equals_golden(t, hidden, dtype, out_dtype):
    from rl_engine.kernels.ops.cuda.moe.hy41_route_plan import slot_fanin_cuda

    plan = golden.build_plan(_ids(t, 29))
    rows = _randn((t * K, hidden), 30, dtype=dtype)
    got = slot_fanin_cuda(rows.cuda(), plan.inv.cuda(), out_dtype)
    assert _same(got.cpu(), golden.slot_fanin(rows, plan.inv, out_dtype))


@needs_cuda
def test_cuda_bindings_keep_their_top_k():
    import rl_engine._C as ext

    with pytest.raises(RuntimeError, match=r"moe_route_plan: .*\[T, 6\]"):
        ext.moe_route_plan(_ids(4, 0, device="cuda"), E)
    for width in (4, 6):
        with pytest.raises(RuntimeError, match=r"moe_route_plan_top16: .*\[T, 16\]"):
            ext.moe_route_plan_top16(_ids(4, 0, device="cuda")[:, :width].contiguous(), E)
