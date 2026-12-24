# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""res_f1: seg8 o_proj / down + residual + F1 norm. The fused entries must be bitwise equal to the
unfused strict composition (seg8 -> [canonical FP32 rank fold, BF16 once] -> CudaFusedAddNormOp),
deterministic, batch invariant, TP-width invariant and CUDA-graph capturable (GPU, SM90 builds).
The CPU test pins the reassociation the kernel's statistic tree relies on."""

import pytest
import torch

HIDDEN = 6656
POST_EPS, PRE_EPS = 1e-8, 1e-5

HAS_SM90 = (
    torch.cuda.is_available()
    and getattr(torch.version, "hip", None) is None
    and torch.cuda.get_device_capability()[0] == 9
)


def _sm90_ext() -> bool:
    if not HAS_SM90:
        return False
    from rl_engine.backends.cuda.gemm.seg8_gemm import seg8_sm90_available
    from rl_engine.backends.cuda.gemm.seg8_res_f1 import seg8_res_f1_sm90_available

    return seg8_sm90_available() and seg8_res_f1_sm90_available()


needs_sm90 = pytest.mark.skipif(not _sm90_ext(), reason="needs SM90 and the seg8 SM90 extension")


# --------------------------------------------------------------------------------------------
# CPU: the kernel's statistic tree is the F1 stride-halving tree, operand for operand
# --------------------------------------------------------------------------------------------


def _stride_halving(v: torch.Tensor) -> torch.Tensor:
    v = v.clone()
    s = v.numel() // 2
    while s:
        v[:s] = v[:s] + v[s : 2 * s]
        s //= 2
    return v[0]


def _warp_redundant(v: torch.Tensor) -> torch.Tensor:
    # row_tree_total: per lane l, a[w] = v[l + 32 w]; cross-warp levels w + 8, + 4, + 2, + 1,
    # then shfl_down 16 .. 1 (lane l < s adds lane l + s).
    a = v.view(16, 32).clone()
    s = 8
    while s:
        a[:s] = a[:s] + a[s : 2 * s]
        s //= 2
    lanes = a[0].clone()
    off = 16
    while off:
        lanes[:off] = lanes[:off] + lanes[off : 2 * off]
        off //= 2
    return lanes[0]


def test_statistic_tree_is_the_f1_block_tree():
    g = torch.Generator().manual_seed(0)
    for trial in range(64):
        mag = torch.exp2(torch.randint(-30, 30, (512,), generator=g).float())
        v = torch.rand(512, generator=g) * mag
        if trial % 4 == 0:
            v[torch.randint(0, 512, (8,), generator=g)] = 2.0**60
        a, b = _stride_halving(v), _warp_redundant(v)
        assert a.view(torch.int32).item() == b.view(torch.int32).item()
    # ... and the order is observable: a left fold differs on the same inputs
    # (tree: (2^24 + 1) + (1 + 1) = 2^24 + 2; left fold: 2^24 + 1 + 1 + 1 = 2^24).
    v = torch.zeros(512)
    v[0], v[1:4] = 2.0**24, 1.0
    left = torch.zeros(())
    for x in v:
        left = left + x
    assert _stride_halving(v).item() == 2.0**24 + 2 == _warp_redundant(v).item()
    assert left.item() == 2.0**24


# --------------------------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------------------------


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(x, y) -> bool:
    return all(torch.equal(_bits(a), _bits(b)) for a, b in zip(x, y))


def _problem(m: int, k: int = 4096, *, w_dtype=torch.bfloat16, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(HIDDEN, k, generator=g, device="cuda") / k**0.5).to(torch.bfloat16)
    pw = (torch.randn(HIDDEN, generator=g, device="cuda") * 0.1).to(w_dtype)
    qw = (torch.randn(HIDDEN, generator=g, device="cuda") * 0.1).to(w_dtype)
    a = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    x = torch.randn(m, HIDDEN, generator=g, device="cuda").to(torch.bfloat16)
    return a, w, x, pw, qw


def _unfused_tp1(a, w, x, pw, qw):
    from rl_engine.backends.cuda.norm.fused_add_norm import CudaFusedAddNormOp
    from rl_engine.ops.gemm import seg8_linear

    return tuple(CudaFusedAddNormOp()(seg8_linear(a, w), x, pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS))


def _roots(a, w, tp):
    from rl_engine.ops.gemm import seg8_linear_partial

    k = a.shape[1] // tp
    return [
        seg8_linear_partial(a[:, r * k : (r + 1) * k].contiguous(), w[:, r * k : (r + 1) * k].contiguous(), tp_world=tp)
        for r in range(tp)
    ]


def _unfused_reduce(roots, x, pw, qw):
    from rl_engine.backends.cuda.norm.fused_add_norm import CudaFusedAddNormOp

    level = list(roots)
    while len(level) > 1:
        level = [level[i] + level[i + 1] for i in range(0, len(level), 2)]
    return tuple(
        CudaFusedAddNormOp()(level[0].to(torch.bfloat16), x, pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS)
    )


@needs_sm90
@pytest.mark.parametrize("m", (0, 1, 8, 64, 333, 2048))
@pytest.mark.parametrize("w_dtype", (torch.bfloat16, torch.float32))
def test_tp1_entry_matches_the_unfused_composition(m, w_dtype):
    from rl_engine.ops.gemm.seg8_res_f1 import seg8_linear_res_f1

    a, w, x, pw, qw = _problem(m, w_dtype=w_dtype)
    with torch.inference_mode():
        got = seg8_linear_res_f1(a, w, x, pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS)
        ref = _unfused_tp1(a, w, x, pw, qw)
    assert all(t.dtype == torch.bfloat16 and tuple(t.shape) == (m, HIDDEN) for t in got)
    assert _same(got, ref)


@needs_sm90
@pytest.mark.parametrize("tp", (1, 2, 4, 8))
@pytest.mark.parametrize("m", (1, 64, 333))
def test_reduce_entry_matches_the_canonical_fold_and_tp1(tp, m):
    from rl_engine.ops.gemm.seg8_res_f1 import seg8_linear_res_f1, seg8_reduce_res_f1

    a, w, x, pw, qw = _problem(m, seed=tp)
    with torch.inference_mode():
        roots = _roots(a, w, tp)
        got = seg8_reduce_res_f1(roots, x, pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS)
        ref = _unfused_reduce(roots, x, pw, qw)
        tp1 = seg8_linear_res_f1(a, w, x, pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS)
    assert _same(got, ref)
    assert _same(got, tp1)


@needs_sm90
def test_edge_rows_zero_signed_zero_and_huge():
    from rl_engine.ops.gemm.seg8_res_f1 import seg8_linear_res_f1, seg8_reduce_res_f1

    a, w, x, pw, qw = _problem(64, seed=5)
    a[:8] = 0.0
    a[8:16] *= 2.0**20
    x = torch.where(torch.rand_like(x, dtype=torch.float32) < 0.3, torch.full_like(x, -0.0), x)
    with torch.inference_mode():
        assert _same(seg8_linear_res_f1(a, w, x, pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS),
                     _unfused_tp1(a, w, x, pw, qw))
        roots = _roots(a, w, 2)
        assert _same(seg8_reduce_res_f1(roots, x, pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS),
                     _unfused_reduce(roots, x, pw, qw))


@needs_sm90
def test_deterministic_and_batch_invariant():
    from rl_engine.ops.gemm.seg8_res_f1 import seg8_linear_res_f1, seg8_reduce_res_f1

    a, w, x, pw, qw = _problem(333, seed=7)
    with torch.inference_mode():
        full1 = seg8_linear_res_f1(a, w, x, pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS)
        roots = _roots(a, w, 2)
        full2 = seg8_reduce_res_f1(roots, x, pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS)
        for _ in range(2):
            assert _same(full1, seg8_linear_res_f1(a.clone(), w, x.clone(), pw, qw,
                                                   post_eps=POST_EPS, pre_eps=PRE_EPS))
        g = torch.Generator().manual_seed(3)
        for size in (1, 7, 64, 200):
            idx = torch.randperm(333, generator=g)[:size].cuda()
            sub1 = seg8_linear_res_f1(a[idx].contiguous(), w, x[idx].contiguous(), pw, qw,
                                      post_eps=POST_EPS, pre_eps=PRE_EPS)
            sub2 = seg8_reduce_res_f1([r[idx].contiguous() for r in roots], x[idx].contiguous(),
                                      pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS)
            assert _same(sub1, tuple(t[idx] for t in full1))
            assert _same(sub2, tuple(t[idx] for t in full2))


@needs_sm90
@pytest.mark.parametrize("m", (1, 8, 64))
def test_cuda_graph_replay_is_bitwise_eager(m):
    from rl_engine.ops.gemm.seg8_res_f1 import seg8_linear_res_f1, seg8_reduce_res_f1

    a, w, x, pw, qw = _problem(m, seed=11)
    with torch.inference_mode():
        roots = _roots(a, w, 2)
        calls = (
            lambda: seg8_linear_res_f1(a, w, x, pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS),
            lambda: seg8_reduce_res_f1(roots, x, pw, qw, post_eps=POST_EPS, pre_eps=PRE_EPS),
        )
        for fn in calls:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    fn()
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = fn()
            graph.replay()
            torch.cuda.synchronize()
            assert _same(out, fn())
