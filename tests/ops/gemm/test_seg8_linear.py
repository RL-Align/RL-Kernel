# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Contract seg8_fp32_sm90.v1: canonical tree (CPU) and the SM90 kernel against its simulated
reference, determinism, batch invariance, schedules and TP shards (GPU, SM90 builds only)."""

import pytest
import torch

from rl_engine.contracts.numerical import load_contract
from rl_engine.contracts.operators import seg8_gemm as contract
from rl_engine.reference.gemm.seg8_fp32 import canonical_tree_fp32, fp64_linear

HAS_SM90 = (
    torch.cuda.is_available()
    and getattr(torch.version, "hip", None) is None
    and torch.cuda.get_device_capability()[0] == 9
)


def _sm90_ext() -> bool:
    if not HAS_SM90:
        return False
    from rl_engine.backends.cuda.gemm.seg8_gemm import seg8_sm90_available

    return seg8_sm90_available()


needs_sm90 = pytest.mark.skipif(not _sm90_ext(), reason="needs SM90 and the seg8 SM90 extension")


# --------------------------------------------------------------------------------------------
# CPU: the tree and the contract constants
# --------------------------------------------------------------------------------------------


def test_canonical_tree_is_the_balanced_order_not_a_left_fold():
    # FP32 addition is not associative: choose partials whose fold order is observable.
    p = torch.tensor([2.0**24, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    parts = p.view(8, 1)
    tree = canonical_tree_fp32(parts)[0]
    expected = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]))
    left = p[0]
    for x in p[1:]:
        left = left + x
    assert torch.equal(tree, expected)
    assert not torch.equal(tree, left)


@pytest.mark.parametrize("s", (1, 2, 4, 8))
def test_subtrees_compose_to_the_canonical_tree(s):
    torch.manual_seed(0)
    parts = torch.randn(8, 4096) * torch.exp2(torch.randint(-20, 20, (8, 4096)).float())
    full = canonical_tree_fp32(parts)
    roots = torch.stack([canonical_tree_fp32(parts[i : i + s]) for i in range(0, 8, s)])
    assert torch.equal(canonical_tree_fp32(roots), full)


def test_muse_reduced_dims_split_into_whole_segments():
    for k in (4096, 6656, 19968):
        assert contract.check_reduced_dim(k) % contract.SEGMENT_MULTIPLE == 0
    for tp in contract.SUPPORTED_TP:
        seg = contract.segments_for_tp(tp)
        for k in (4096, 19968):
            assert contract.check_reduced_dim(k // tp, seg) == k // 8
    with pytest.raises(ValueError):
        contract.check_reduced_dim(4096 + 64)
    with pytest.raises(ValueError):
        contract.segments_for_tp(3)


# --------------------------------------------------------------------------------------------
# GPU: the kernel itself
# --------------------------------------------------------------------------------------------


def _rand(m, n, k, seed=0, kind="randn"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(m, k, device="cuda", generator=g)
    w = torch.randn(n, k, device="cuda", generator=g) * k**-0.5
    if kind == "wide":
        a = a * torch.exp2(torch.randint(-30, 30, (m, k), device="cuda", generator=g).float())
        w = w * torch.exp2(torch.randint(-30, 30, (n, k), device="cuda", generator=g).float())
    return a.to(torch.bfloat16), w.to(torch.bfloat16)


@needs_sm90
@pytest.mark.parametrize(
    "m,n,k,kind",
    [
        (1, 256, 6656, "randn"),
        (37, 4096, 6656, "randn"),
        (200, 520, 4096, "wide"),
        (129, 6656, 4096, "randn"),
        (64, 136, 19968, "randn"),
        (300, 1000, 1536, "wide"),
    ],
)
def test_bitwise_equal_to_simulated_reference_and_fp64_accurate(m, n, k, kind):
    from rl_engine.ops.gemm import seg8_linear
    from rl_engine.reference.gemm.seg8_fp32 import seg8_reference_linear

    a, w = _rand(m, n, k, seed=m + n + k, kind=kind)
    with torch.no_grad():
        out = seg8_linear(a, w)
        ref = seg8_reference_linear(a, w)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    tol = load_contract()["accuracy"]["default"]["reduction"]["bfloat16"]
    exact = fp64_linear(a, w)
    assert bool(((out.double() - exact).abs() <= tol["atol"] + tol["rtol"] * exact.abs()).all())


@needs_sm90
def test_deterministic_and_batch_invariant():
    from rl_engine.ops.gemm import seg8_linear

    a, w = _rand(300, 1024, 4096, seed=7)
    with torch.no_grad():
        runs = [seg8_linear(a.clone(), w.clone()) for _ in range(3)]
        assert all(torch.equal(runs[0], r) for r in runs[1:])
        idx = torch.tensor([299, 0, 5, 128, 127, 42], device="cuda")
        filler, _ = _rand(50, 8, 4096, seed=8)
        sub = seg8_linear(torch.cat([filler[:17], a[idx], filler[17:]]), w)[17:23]
        assert torch.equal(sub, runs[0][idx])
        for r in (0, 129, 299):
            assert torch.equal(seg8_linear(a[r : r + 1], w), runs[0][r : r + 1])
        chunks = torch.cat([seg8_linear(a[:100], w), seg8_linear(a[100:], w)])
        assert torch.equal(chunks, runs[0])


@needs_sm90
def test_every_schedule_gives_the_same_bytes():
    from rl_engine.backends.cuda.gemm.seg8_gemm import seg8_linear_forward

    a, w = _rand(130, 384, 6656, seed=9)
    with torch.no_grad():
        outs = [
            seg8_linear_forward(a, w, schedule=s, cluster_n=cn, max_ctas=mc)
            for s in (8, 4, 2, 1)
            for cn in (1, 2)
            for mc in (0, 3)
        ]
        roots = [seg8_linear_forward(a, w, schedule=s, out_fp32=True) for s in (8, 4, 2, 1)]
    assert all(torch.equal(outs[0], o) for o in outs[1:])
    assert all(torch.equal(roots[0].view(torch.int32), r.view(torch.int32)) for r in roots[1:])
    assert torch.equal(roots[0].to(torch.bfloat16), outs[0])


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32) if t.dtype == torch.float32 else t.view(torch.int16)


@needs_sm90
@pytest.mark.parametrize("m", (1, 8, 40, 70, 300))
def test_ticket_fold_gives_the_combine_kernel_bytes(m):
    from rl_engine.backends.cuda.gemm.seg8_gemm import seg8_linear_forward

    # N = 640: five N-tiles, so a 2-CTA cluster launch has a padding CTA without a ticket.
    # M <= 8 folds in the GEMM at every subtree count (cluster_n 1: the one-warpgroup instance,
    # 128 consumer threads; cluster_n 2: 256); M = 40 / 70 / 300 fold in the GEMM with two
    # subtrees (at most one CTA per SM; M = 40 one-warpgroup) and use the combine kernel otherwise.
    a, w = _rand(m, 640, 4096, seed=11)
    with torch.no_grad():
        for s in (4, 2, 1):
            for cn in (1, 2):
                for out_fp32 in (False, True):
                    kw = dict(schedule=s, cluster_n=cn, out_fp32=out_fp32)
                    ref = seg8_linear_forward(a, w, fused_fold=False, **kw)
                    for _ in range(3):  # the tickets are back at zero after every launch
                        assert torch.equal(_bits(seg8_linear_forward(a, w, **kw)), _bits(ref))


@needs_sm90
@pytest.mark.parametrize(("m", "s"), ((8, 1), (64, 4)))
def test_ticket_fold_streams_beyond_the_slots_and_graph_replay(m, s):
    from rl_engine.backends.cuda.gemm.seg8_gemm import seg8_linear_forward

    # Both take the ticket fold in the one-warpgroup instance: M = 8 with eight subtrees (decode),
    # M = 64 with two subtrees on 8 CTAs.
    a, w = _rand(m, 512, 6656, seed=12)
    with torch.no_grad():
        ref = seg8_linear_forward(a, w, schedule=s, fused_fold=False)
        # More streams than ticket slots: slotted streams fold in the GEMM, the rest fall back.
        streams = [torch.cuda.Stream() for _ in range(contract.TICKET_SLOTS + 2)]
        outs = []
        for st in streams:
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                outs.append([seg8_linear_forward(a, w, schedule=s) for _ in range(3)])
        torch.cuda.synchronize()
        assert all(torch.equal(_bits(o), _bits(ref)) for per in outs for o in per)

        static_a = a.clone()
        g = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            seg8_linear_forward(static_a, w, schedule=s)  # warm up outside the capture
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(g):
            static_out = seg8_linear_forward(static_a, w, schedule=s)
        for seed in (13, 14, 15):
            new_a, _ = _rand(m, 512, 6656, seed=seed)
            static_a.copy_(new_a)
            g.replay()
            torch.cuda.synchronize()
            eager = seg8_linear_forward(new_a, w, schedule=s, fused_fold=False)
            assert torch.equal(_bits(static_out), _bits(eager))


@needs_sm90
@pytest.mark.parametrize("tp", (2, 4, 8))
def test_tp_shards_reproduce_tp1(tp):
    from rl_engine.ops.gemm import seg8_linear, seg8_linear_partial

    a, w = _rand(96, 512, 4096, seed=tp)
    with torch.no_grad():
        full = seg8_linear(a, w)
        width = 4096 // tp
        roots = [
            seg8_linear_partial(
                a[:, r * width : (r + 1) * width].contiguous(),
                w[:, r * width : (r + 1) * width].contiguous(),
                tp_world=tp,
            )
            for r in range(tp)
        ]
        total = canonical_tree_fp32(torch.stack(roots)).to(torch.bfloat16)
        assert torch.equal(total, full)
        cols = 512 // tp
        for r in range(tp):
            shard = seg8_linear(a, w[r * cols : (r + 1) * cols].contiguous())
            assert torch.equal(shard, full[:, r * cols : (r + 1) * cols])


@needs_sm90
def test_fails_closed_under_autograd_and_bad_shapes():
    from rl_engine.ops.gemm import seg8_linear

    a, w = _rand(8, 64, 4096, seed=3)
    with pytest.raises(NotImplementedError):
        seg8_linear(a.requires_grad_(), w)
    with pytest.raises(ValueError):
        seg8_linear(torch.zeros(8, 4096 + 64, device="cuda", dtype=torch.bfloat16),
                    torch.zeros(64, 4096 + 64, device="cuda", dtype=torch.bfloat16))
