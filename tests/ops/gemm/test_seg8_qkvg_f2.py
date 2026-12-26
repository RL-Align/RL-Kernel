# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fused q|k|v|gate projection + F2 on seg8_fp32_sm90.v1 (docs/contracts/seg8-qkvg-f2.md).

CPU: the schedule (tail split) and the register / lane mappings of F2's fixed pair tree used by the
GEMM epilogue and the combine kernel. GPU (SM90 builds): raw-bit equality with the unfused
composition (seg8_linear per projection -> F2 CUDA), schedule invariance, TP2 shards and CUDA-graph
capture + replay.
"""

import pytest
import torch

from rl_engine.backends.cuda.gemm.seg8_qkvg_f2 import schedule, select_tail_split
from rl_engine.contracts.operators import seg8_gemm as contract
from rl_engine.reference.gemm.seg8_fp32 import canonical_tree_fp32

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

MUSE_K = 6656


def _n_total(hq, hk):
    return 2 * (hq + hk) * 128


# --------------------------------------------------------------------------------------------
# CPU: schedule
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "m, hq, hk, expected",
    [
        (2048, 16, 1, (16, 4)),  # TP2: 544 CTAs = 4 waves + 16 -> 512 + 32 tail x 4
        (2048, 32, 2, (16, 4)),  # TP1: 1088 = 8 waves + 32 -> 1056 + 32 x 4
        (8192, 16, 1, (32, 2)),  # TP2: 2176 = 16 waves + 64 -> 2112 + 64 x 2
        (8192, 32, 2, (0, 1)),  # TP1: 4352 = 32 waves + 128 (tail too large)
    ],
)
def test_tail_split_of_the_muse_prefill_grids(m, hq, hk, expected):
    per_cta, cn, tg, tz = schedule(m, _n_total(hq, hk))
    assert (per_cta, cn) == (8, 2)
    assert (tg, tz) == expected
    if tg:
        m_tiles, n_tiles = -(-m // 128), _n_total(hq, hk) // 128
        ctas = m_tiles * -(-n_tiles // cn) * cn
        tail_ctas = tg * cn
        # the tail covers every CTA past the last full wave and fits one wave as subtree items
        assert tail_ctas * tz <= 132 and ctas - tail_ctas <= (ctas // 132) * 132


@pytest.mark.parametrize("m", (1, 8, 64))
@pytest.mark.parametrize("hq, hk", ((32, 2), (16, 1)))
def test_decode_keeps_the_subtree_schedule_without_tail(m, hq, hk):
    per_cta, _, tg, tz = schedule(m, _n_total(hq, hk))
    assert per_cta < 8 and (tg, tz) == (0, 1)


def test_tail_split_never_without_a_partial_wave_or_beyond_one_wave():
    assert select_tail_split(1, 68, 1) == (0, 1)  # 68 CTAs: less than one wave
    assert select_tail_split(66, 2, 2) == (0, 1)  # 132 CTAs: exactly one wave
    assert select_tail_split(33, 8, 2) == (0, 1)  # 264 CTAs: two full waves
    for m_tiles in range(1, 80):
        for n_tiles in (2, 3, 34, 68, 69):
            for cn in (1, 2):
                tg, tz = select_tail_split(m_tiles, n_tiles, cn)
                groups = m_tiles * -(-n_tiles // cn)
                assert 0 <= tg < groups
                assert (tg == 0) == (tz == 1)
                if tg:
                    assert tz in (2, 4, 8) and tg * cn * tz <= 132


@pytest.mark.parametrize("z", (2, 4, 8))
def test_tail_subtree_roots_fold_to_the_canonical_tree(z):
    # A tail CTA folds the first 8 / z cases of the 8-segment fold (its subtree root), the combine
    # folds the z roots with the top of the tree.
    torch.manual_seed(0)
    parts = torch.randn(8, 4096) * torch.exp2(torch.randint(-24, 24, (8, 4096)).float())
    s = 8 // z
    roots = torch.stack([canonical_tree_fp32(parts[i * s : (i + 1) * s]) for i in range(z)])
    assert torch.equal(canonical_tree_fp32(roots), canonical_tree_fp32(parts))


# --------------------------------------------------------------------------------------------
# CPU: F2 pair tree mappings (FP32 CPU adds are IEEE RNE, like __fadd_rn)
# --------------------------------------------------------------------------------------------


def _f2_tree(sq):
    """F2's fixed tree: for s = 64 .. 1, a[d] = a[d] + a[d + s] for d < s."""

    a = sq.clone()
    s = 64
    while s:
        a[:, :s] = a[:, :s] + a[:, s : 2 * s]
        s //= 2
    return a[:, 0]


def _wide_squares(rows=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, 128, generator=g) * torch.exp2(
        torch.randint(-30, 30, (rows, 128), generator=g).float()
    )
    x = x.bfloat16().float()
    return x * x


def test_fragment_tree_mapping_equals_f2_tree():
    # GEMM epilogue: lane quad q = l % 4 holds columns 8 j + 2 q + e (j < 16, e < 2) of a row.
    sq = _wide_squares()
    lanes = []
    for q in range(4):
        per_e = []
        for e in range(2):
            v = [sq[:, 8 * j + 2 * q + e] for j in range(16)]
            a = [v[j] + v[j + 8] for j in range(8)]  # s = 64
            a = [a[j] + a[j + 4] for j in range(4)]  # s = 32
            a = [a[0] + a[2], a[1] + a[3]]  # s = 16
            per_e.append(a[0] + a[1])  # s = 8
        lanes.append(per_e)
    for xor in (2, 1):  # s = 4 (lane ^ 2), s = 2 (lane ^ 1): butterflies
        lanes = [[lanes[q][e] + lanes[q ^ xor][e] for e in range(2)] for q in range(4)]
    ref = _f2_tree(sq)
    for q in range(4):
        assert torch.equal((lanes[q][0] + lanes[q][1]).view(torch.int32), ref.view(torch.int32))


def test_warp_tree_mapping_equals_f2_tree():
    # Combine kernel: lane l holds columns 4 l + c (c < 4) of a row.
    sq = _wide_squares(seed=1)
    lanes = [[sq[:, 4 * l + c] for c in range(4)] for l in range(32)]
    for xor in (16, 8, 4, 2, 1):  # s = 64, 32, 16, 8, 4
        lanes = [[lanes[l][c] + lanes[l ^ xor][c] for c in range(4)] for l in range(32)]
    ref = _f2_tree(sq)
    for l in range(32):
        a = lanes[l]
        got = (a[0] + a[2]) + (a[1] + a[3])  # s = 2, s = 1
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32))


# --------------------------------------------------------------------------------------------
# GPU: the kernels against the unfused composition (raw bits)
# --------------------------------------------------------------------------------------------


def _bits(t):
    return t.contiguous().view(torch.int16)


def _case(m, hq, hk, seed, local_positions="spread"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    h = (torch.randn(m, MUSE_K, device="cuda", generator=g) * 2).bfloat16()
    w = torch.randn(_n_total(hq, hk), MUSE_K, device="cuda", generator=g) * MUSE_K**-0.5
    w = w.bfloat16()
    if m >= 4:  # signed zeros and a large row
        h[0] = 0.0
        h[1] = -0.0
        h[2] = h[2] * 16
    if local_positions == "spread":
        pos = (2047 + 4093 * torch.arange(m, device="cuda", dtype=torch.int64)) % 32768
    else:
        pos = torch.arange(m, device="cuda", dtype=torch.int64)
    return h, w, pos


@pytest.fixture(scope="module")
def table():
    from rl_engine.ops.rope.rope_table import build_shared_rope_table

    return build_shared_rope_table(32768, device="cuda")


def _compose(h, w, pos, cos, sin, is_local, hq, hk):
    from rl_engine.ops.gemm import seg8_linear
    from rl_engine.ops.rope.qknorm_scaled_rope import qknorm_scaled_rope_forward

    m = h.shape[0]
    nq, nkv = hq * 128, hk * 128
    q = seg8_linear(h, w[:nq]).view(m, hq, 128)
    k = seg8_linear(h, w[nq : nq + nkv]).view(m, hk, 128)
    v = seg8_linear(h, w[nq + nkv : nq + 2 * nkv]).view(m, hk, 128)
    g = seg8_linear(h, w[nq + 2 * nkv :])
    r = qknorm_scaled_rope_forward(
        q, k, pos if is_local else None, cos if is_local else None, sin if is_local else None,
        is_local=is_local, backend="cuda",
    )
    return r.query, r.key, v, g


def _assert_same(a, b):
    for x, y in zip(a, b):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert torch.equal(_bits(x), _bits(y))


@needs_sm90
@pytest.mark.parametrize("is_local", (True, False))
@pytest.mark.parametrize("hq, hk", ((32, 2), (16, 1)))
@pytest.mark.parametrize("m", (1, 8, 64, 200, 2048))
def test_fused_equals_unfused_composition_raw_bits(table, m, hq, hk, is_local):
    from rl_engine.ops.gemm import seg8_qkvg_f2

    cos, sin = table
    positions = "spread" if m <= 64 else "arange"
    h, w, pos = _case(m, hq, hk, seed=17 * m + hq, local_positions=positions)
    with torch.inference_mode():
        got = seg8_qkvg_f2(h, w, pos, cos, sin, is_local=is_local, q_heads=hq, kv_heads=hk)
        ref = _compose(h, w, pos, cos, sin, is_local, hq, hk)
    _assert_same(got, ref)


@needs_sm90
@pytest.mark.parametrize("is_local", (True, False))
@pytest.mark.parametrize("m", (1000, 1050))  # last M-tile 104 / 26 rows: TMA clips rows >= M
def test_staged_epilogue_partial_last_tile_raw_bits(table, m, is_local):
    from rl_engine.ops.gemm import seg8_qkvg_f2

    cos, sin = table
    h, w, pos = _case(m, 32, 2, seed=3 * m, local_positions="spread")
    assert schedule(m, w.shape[0])[0] == 8
    with torch.inference_mode():
        got = seg8_qkvg_f2(h, w, pos, cos, sin, is_local=is_local, q_heads=32, kv_heads=2)
        ref = _compose(h, w, pos, cos, sin, is_local, 32, 2)
    _assert_same(got, ref)


@needs_sm90
@pytest.mark.parametrize("is_local", (True, False))
def test_tail_split_is_schedule_only(table, is_local):
    from rl_engine.backends.cuda.gemm.seg8_qkvg_f2 import seg8_qkvg_f2_forward

    cos, sin = table
    h, w, pos = _case(2048, 16, 1, seed=5, local_positions="arange")
    assert schedule(2048, w.shape[0])[2] > 0
    with torch.inference_mode():
        a = seg8_qkvg_f2_forward(h, w, pos, cos, sin, is_local=is_local, q_heads=16, kv_heads=1)
        b = seg8_qkvg_f2_forward(
            h, w, pos, cos, sin, is_local=is_local, q_heads=16, kv_heads=1, tail_split=False
        )
    _assert_same(a, b)


@needs_sm90
@pytest.mark.parametrize("is_local", (True, False))
@pytest.mark.parametrize("m, hq, hk", ((2048, 16, 1), (2048, 32, 2), (8192, 16, 1)))
def test_persistent_grid_is_schedule_only(table, m, hq, hk, is_local):
    from rl_engine.backends.cuda.gemm.seg8_qkvg_f2 import seg8_qkvg_f2_forward

    cos, sin = table
    h, w, pos = _case(m, hq, hk, seed=11, local_positions="arange")
    assert schedule(m, w.shape[0])[0] == 8
    kw = dict(is_local=is_local, q_heads=hq, kv_heads=hk)
    with torch.inference_mode():
        a = seg8_qkvg_f2_forward(h, w, pos, cos, sin, **kw)
        b = seg8_qkvg_f2_forward(h, w, pos, cos, sin, persistent=False, **kw)
        c = seg8_qkvg_f2_forward(h, w, pos, cos, sin, persistent=False, tail_split=False, **kw)
    _assert_same(a, b)
    _assert_same(a, c)


@needs_sm90
@pytest.mark.parametrize("is_local", (True, False))
def test_tp2_shards_equal_tp1_slices(table, is_local):
    from rl_engine.ops.gemm import seg8_qkvg_f2

    cos, sin = table
    h, w, pos = _case(2048, 32, 2, seed=9, local_positions="arange")
    nq, nkv = 4096, 256
    wq, wk, wv, wg = w[:nq], w[nq : nq + nkv], w[nq + nkv : nq + 2 * nkv], w[nq + 2 * nkv :]
    with torch.inference_mode():
        full = seg8_qkvg_f2(h, w, pos, cos, sin, is_local=is_local, q_heads=32, kv_heads=2)
        for r in (0, 1):
            wr = torch.cat(
                [wq[r * 2048 : (r + 1) * 2048], wk[r * 128 : (r + 1) * 128],
                 wv[r * 128 : (r + 1) * 128], wg[r * 2048 : (r + 1) * 2048]]
            ).contiguous()
            o = seg8_qkvg_f2(h, wr, pos, cos, sin, is_local=is_local, q_heads=16, kv_heads=1)
            _assert_same(
                o,
                [full[0][:, r * 16 : (r + 1) * 16], full[1][:, r : r + 1], full[2][:, r : r + 1],
                 full[3][:, r * 2048 : (r + 1) * 2048]],
            )


@needs_sm90
@pytest.mark.parametrize("is_local", (True, False))
@pytest.mark.parametrize("m", (1, 8, 64))
def test_cuda_graph_capture_replay_equals_eager(table, m, is_local):
    from rl_engine.ops.gemm import seg8_qkvg_f2

    cos, sin = table
    h, w, pos = _case(m, 32, 2, seed=31 + m)

    def run():
        with torch.inference_mode():
            return seg8_qkvg_f2(h, w, pos, cos, sin, is_local=is_local, q_heads=32, kv_heads=2)

    eager = run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()  # warm-up on the capture stream
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        out = run()
    graph.replay()
    torch.cuda.synchronize()
    _assert_same(out, eager)
    h2, _, pos2 = _case(m, 32, 2, seed=77 + m)
    h.copy_(h2)
    pos.copy_(pos2)
    graph.replay()
    torch.cuda.synchronize()
    _assert_same(out, run())
