# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""seg8_fp32_sm90.v1 MN-major (transposed) operand mode and the strict gate/up + SwiGLU op.

GPU tests (SM90 or SM100 builds): the MN-major GEMM read in place gives the bytes of the K-major GEMM
on the transposed copies for every schedule; the trimmed fixed-cost instances (``seg8_gemm_trim``)
give the bytes of the default instances in every mode and schedule; the lane-grouped MN-major call
gives the bytes of the per-lane calls; the vectorized packed F5 kernels give the bytes of the scalar
packed kernels (raw bits, every BF16 bit-pattern class incl. NaN payloads, +-0, +-inf and
subnormals); the fused forward (split-B tile + SwiGLU epilogue) gives the bytes of the merged seg8
GEMM -> F5 for every schedule; and the op's forward / backward equal the strict composition
(separate seg8 GEMMs on K-major copies -> F5). CPU tests: the weight layout and the protocol surface.
"""

import pytest
import torch

from tests.helpers.strict_build import strict_major

needs_seg8 = pytest.mark.skipif(not strict_major(), reason="needs SM90 or SM100 and its seg8 build")
needs_sm90 = pytest.mark.skipif(strict_major() != 9, reason="an SM90 schedule; needs that build")
needs_sm100 = pytest.mark.skipif(strict_major() != 10, reason="an SM100 schedule; needs that build")


# --------------------------------------------------------------------------------------------
# CPU
# --------------------------------------------------------------------------------------------


def test_protocol_surface_and_weight_layout():
    from rl_engine.ops.gemm import seg8_gateup_swiglu as op

    for fn in ("prepare_weights", "gateup_swiglu", "gateup_swiglu_train", "gateup_swiglu_backward",
               "unpack_weight_grad"):
        assert callable(getattr(op, fn))
    assert "seg8" in op.STRICT_KERNEL_REGEX
    wg = torch.randn(16, 8).to(torch.bfloat16)
    wu = torch.randn(16, 8).to(torch.bfloat16)
    wp = op.prepare_weights(wg, wu)
    assert torch.equal(wp["w_gu"], torch.cat([wg, wu]))
    # The backward's per-lane weights are row views of the merged weight (no second copy).
    assert wp["wg"].is_contiguous() and wp["wu"].is_contiguous()
    assert wp["wg"].data_ptr() == wp["w_gu"].data_ptr()
    assert wp["wu"].data_ptr() == wp["w_gu"][16:].data_ptr()
    assert torch.equal(wp["wg"], wg) and torch.equal(wp["wu"], wu)
    with pytest.raises(ValueError):
        op.prepare_weights(wg, wu[:8])


def test_trim_entry_surface():
    from rl_engine.backends.cuda.gemm import seg8gu_gemm as seg8_gemm

    assert callable(seg8_gemm.seg8_gemm_trim) and "seg8_gemm_trim" in seg8_gemm.__all__
    if seg8_gemm.seg8_sm90_available():
        from rl_engine.backends.extension import _C

        assert callable(_C.seg8_gemm_sm90_trim)


def test_static_routes_of_the_muse_gate_up_shapes(monkeypatch):
    """CPU: every route is a static function of the shapes. Inference: decode (M <= 64) takes the
    partial-tree tail, M = 2048 the trimmed GEMM + vectorized F5, M = 8192 the fused split-B
    launch (TP1 and TP2). dW: the persistent TMA-store grid at T = 2048, trimmed at T = 8192."""
    from rl_engine.backends import extension
    from rl_engine.ops.gemm import seg8_gateup_swiglu as op

    monkeypatch.setattr(extension, "sm100_build", lambda: True)  # one fused launch at every M
    for m in (1, 64, 2048, 8192):
        assert op._forward_route(m, 2 * 19968) == "fused"
        assert op._forward_route(m, 2 * 4000) == "gemm_f5"
    monkeypatch.setattr(extension, "sm100_build", lambda: False)
    for n2 in (2 * 19968, 2 * 9984):
        for m in (1, 8, 64):
            assert op._forward_route(m, n2) == "partial_tree"
        assert op._forward_route(2048, n2) == "gemm_f5"
        assert op._forward_route(8192, n2) == "fused"
    # Ns not a multiple of 64: the split-B tile cannot read the packed weight; GEMM + F5.
    assert op._forward_route(8192, 2 * 4000) == "gemm_f5"
    # M > 64 with a partial-subtree schedule (narrow N): GEMM + F5, not the decode tail.
    assert op._forward_route(512, 2048) == "gemm_f5"
    assert op._dw_persistent(2048) and op._dw_persistent(4096)
    assert not op._dw_persistent(4608) and not op._dw_persistent(8192)


# --------------------------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------------------------


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _rand(shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).to(torch.bfloat16)


def _kmajor_reference_copy(t: torch.Tensor) -> torch.Tensor:
    """Transposed contiguous copy: builds the K-major reference call only (never the strict path)."""

    return t.t().contiguous()


@needs_seg8
@pytest.mark.parametrize(
    "a_mn,m,n,k,segments",
    [
        (False, 300, 520, 4096, 8),   # dX: dY [M, N_lane] @ W_lane [N_lane, K] read MN-major
        (False, 129, 136, 2048, 4),   # dX of a TP2 rank (4 segments), partial tiles
        (False, 64, 384, 1024, 8),
        (True, 1000, 520, 1024, 8),   # dW: dY^T [N, T] @ X [T, K] over T tokens, both MN-major
        (True, 136, 264, 512, 8),
        (True, 256, 128, 4096, 8),
    ],
)
def test_mn_major_equals_k_major_on_transposed_copies(a_mn, m, n, k, segments):
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_gemm_mn, seg8_linear_forward

    a_stored = _rand((k, m) if a_mn else (m, k), seed=m + n + k)
    w_stored = _rand((k, n), seed=m + n + k + 1, scale=k**-0.5)
    a_kmajor = _kmajor_reference_copy(a_stored) if a_mn else a_stored
    w_kmajor = _kmajor_reference_copy(w_stored)
    schedules = [s for s in (8, 4, 2, 1) if s <= segments]
    with torch.no_grad():
        for out_fp32 in (False, True):
            ref = seg8_linear_forward(a_kmajor, w_kmajor, segments=segments, out_fp32=out_fp32)
            for s in schedules:
                for cm in (1, 2):
                    for cn in (1, 2):
                        out = seg8_gemm_mn(a_stored, w_stored, a_mn=a_mn, segments=segments,
                                           out_fp32=out_fp32, schedule=s, cluster_m=cm,
                                           cluster_n=cn)
                        assert out.shape == (m, n)
                        assert torch.equal(_bits(out), _bits(ref)), (s, cm, cn, out_fp32)


def _random_bf16_bits(shape, seed: int) -> torch.Tensor:
    """Uniform random 16-bit patterns: every exponent, NaN payloads, +-inf, +-0, subnormals."""

    g = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randint(-(2**15), 2**15, shape, dtype=torch.int32, generator=g).to(torch.int16)
    special = torch.tensor([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0x0001, 0x8001,
                            0x3F80, 0xBF80, 0x42B2, 0xC2B2, 0x4300, 0xC300], dtype=torch.int32)
    flat = raw.view(-1)
    flat[: min(flat.numel(), special.numel())] = special[: flat.numel()].to(torch.int16)
    return raw.view(torch.bfloat16).cuda()


def _mixed_bf16(shape, seed: int) -> torch.Tensor:
    """Mostly realistic activations (|x| <~ 30) with a share of arbitrary bit patterns."""

    g = torch.Generator(device="cpu").manual_seed(seed)
    real = (torch.randn(shape, generator=g) * 6.0).to(torch.bfloat16)
    wild = _random_bf16_bits(shape, seed + 1).cpu()
    pick = torch.rand(shape, generator=g) < 0.125
    return torch.where(pick, wild, real).cuda()


_F5_SHAPES = [(1, 19968), (3, 19968), (64, 9984), (257, 9984), (5, 8), (70000, 8), (2, 4104)]


@needs_seg8
@pytest.mark.parametrize(
    "a_mn,b_mn,m,n,k,segments",
    [
        (False, False, 300, 520, 4096, 8),  # forward, partial M and N tiles (N % 128 == 8)
        (False, False, 1, 1032, 1024, 8),   # decode row, unclustered (one M-tile)
        (False, False, 64, 384, 512, 8),    # 1 k-tile per segment: fewer k-tiles than stages
        (False, True, 300, 520, 4096, 8),   # dX
        (False, True, 129, 136, 2048, 4),   # dX of a TP2 rank
        (True, True, 1000, 520, 1024, 8),   # dW over tokens
        (True, True, 136, 264, 512, 8),
    ],
)
def test_trim_instances_equal_default_instances(a_mn, b_mn, m, n, k, segments):
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import (
        seg8_gemm_mn,
        seg8_gemm_trim,
        seg8_linear_forward,
    )

    a = _rand((k, m) if a_mn else (m, k), seed=3 * m + n + k)
    w = _rand((k, n) if b_mn else (n, k), seed=3 * m + n + k + 1, scale=k**-0.5)
    schedules = [s for s in (8, 4, 2, 1) if s <= segments]
    with torch.no_grad():
        for out_fp32 in (False, True):
            if b_mn:
                ref = seg8_gemm_mn(a, w, a_mn=a_mn, segments=segments, out_fp32=out_fp32)
            else:
                ref = seg8_linear_forward(a, w, segments=segments, out_fp32=out_fp32)
            for s in schedules:
                for cn in (1, 2):
                    out = seg8_gemm_trim(a, w, a_mn=a_mn, b_mn=b_mn, segments=segments,
                                         out_fp32=out_fp32, schedule=s, cluster_n=cn)
                    assert out.shape == (m, n)
                    assert torch.equal(_bits(out), _bits(ref)), (s, cn, out_fp32)
                    again = seg8_gemm_trim(a, w, a_mn=a_mn, b_mn=b_mn, segments=segments,
                                           out_fp32=out_fp32, schedule=s, cluster_n=cn)
                    assert torch.equal(_bits(again), _bits(out)), (s, cn, out_fp32)


@needs_seg8
@pytest.mark.parametrize("rows,width", _F5_SHAPES)
@pytest.mark.parametrize("gen", (_random_bf16_bits, _mixed_bf16))
def test_vec_packed_f5_matches_the_scalar_kernels_bits(rows, width, gen):
    from rl_engine.backends.extension import _C

    gu = gen((rows, 2 * width), 11)
    dy = gen((rows, width), 31)
    s = _C.swiglu_packed_forward_vec(gu)
    assert s.shape == (rows, width) and s.dtype == torch.bfloat16
    assert torch.equal(_bits(s), _bits(_C.swiglu_packed_forward(gu)))
    assert torch.equal(
        _bits(s), _bits(_C.swiglu_forward(gu[:, :width].contiguous(), gu[:, width:].contiguous()))
    )
    dgu = _C.swiglu_packed_backward_dgu_vec(dy, gu)
    assert dgu.shape == gu.shape and dgu.dtype == torch.bfloat16
    ref_g, ref_u = _C.swiglu_packed_backward(dy, gu)
    assert torch.equal(_bits(dgu[:, :width]), _bits(ref_g))
    assert torch.equal(_bits(dgu[:, width:]), _bits(ref_u))


@needs_seg8
def test_vec_packed_f5_fails_closed():
    from rl_engine.backends.extension import _C

    gu = _rand((4, 2 * 12), seed=1)  # intermediate 12 is not a multiple of 8
    with pytest.raises(RuntimeError):
        _C.swiglu_packed_forward_vec(gu)
    with pytest.raises(RuntimeError):
        _C.swiglu_packed_forward_vec(_rand((4, 32), seed=2).float())
    with pytest.raises(RuntimeError):
        _C.swiglu_packed_backward_dgu_vec(_rand((4, 8), seed=3), _rand((4, 32), seed=4))


@needs_seg8
@pytest.mark.parametrize(
    "m,n,k_lane,seg_per_lane",
    [
        (512, 640, 2048, 8),   # TP1 dX lanes: 8 segments per lane
        (300, 136, 1024, 4),   # TP2 rank: 4 segments per lane, partial tiles
        (129, 264, 128, 2),    # TP4 rank
        (64, 128, 320, 1),     # TP8 rank: one 320-wide segment per lane
    ],
)
def test_mn_lanes_equal_the_per_lane_calls(m, n, k_lane, seg_per_lane):
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_gemm_mn, seg8_gemm_mn_lanes

    a = _rand((m, 2 * k_lane), seed=m + n)                       # [d_gate | d_up]
    w = _rand((2 * k_lane, n), seed=m + n + 1, scale=k_lane**-0.5)  # [W_gate; W_up] read MN-major
    with torch.no_grad():
        roots = [
            seg8_gemm_mn(a[:, l * k_lane:(l + 1) * k_lane].contiguous(),
                         w[l * k_lane:(l + 1) * k_lane], a_mn=False, segments=seg_per_lane,
                         out_fp32=True, schedule=seg_per_lane)
            for l in (0, 1)
        ]
        for cm in (1, 2):
            for cn in (1, 2):
                part = seg8_gemm_mn_lanes(a, w, lanes=2, seg_per_lane=seg_per_lane,
                                          combine=False, cluster_m=cm, cluster_n=cn)
                assert part.shape == (2, m, n) and part.dtype == torch.float32
                assert torch.equal(_bits(part[0]), _bits(roots[0])), (cm, cn)
                assert torch.equal(_bits(part[1]), _bits(roots[1])), (cm, cn)
                dx = seg8_gemm_mn_lanes(a, w, lanes=2, seg_per_lane=seg_per_lane, combine=True,
                                        cluster_m=cm, cluster_n=cn)
                assert dx.shape == (m, n) and dx.dtype == torch.bfloat16
                assert torch.equal(_bits(dx), _bits((roots[0] + roots[1]).to(torch.bfloat16)))


@needs_seg8
def test_mn_lanes_fail_closed():
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_gemm_mn_lanes

    a = _rand((64, 1024), seed=1)
    w = _rand((1024, 128), seed=2)
    with pytest.raises(ValueError):
        seg8_gemm_mn_lanes(a, w, lanes=4, seg_per_lane=2, combine=True)  # combine needs 2 lanes
    with pytest.raises(ValueError):
        seg8_gemm_mn_lanes(a, w, lanes=2, seg_per_lane=16, combine=True)  # not a contract size
    with pytest.raises(ValueError):  # lane K 384 / 8 = 48 is not a multiple of 64
        seg8_gemm_mn_lanes(a[:, :768].contiguous(), w[:768], lanes=2, seg_per_lane=8,
                           combine=True)
    with pytest.raises(RuntimeError):
        seg8_gemm_mn_lanes(a, w[:512], lanes=2, seg_per_lane=4, combine=True)  # K mismatch


@needs_seg8
@pytest.mark.parametrize(
    "m,n,k_lane,seg_per_lane",
    [
        (512, 640, 2048, 8),   # TP1 dX lanes
        (300, 136, 1024, 4),   # TP2 rank, partial tiles
        (2050, 264, 256, 2),   # TP4 rank, several M-tiles (cluster_n = 2 multicast)
        (64, 128, 320, 1),     # TP8 rank
    ],
)
def test_mn_lanes_trim_equal_the_untrimmed_lanes(m, n, k_lane, seg_per_lane):
    """``trim=True`` (the trimmed MN-major instances) gives the bytes of the untrimmed lanes and
    of the per-lane calls, roots and combined, for both cluster_n."""
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_gemm_mn, seg8_gemm_mn_lanes

    a = _rand((m, 2 * k_lane), seed=m + n + 5)
    w = _rand((2 * k_lane, n), seed=m + n + 6, scale=k_lane**-0.5)
    with torch.no_grad():
        roots = [
            seg8_gemm_mn(a[:, l * k_lane:(l + 1) * k_lane].contiguous(),
                         w[l * k_lane:(l + 1) * k_lane], a_mn=False, segments=seg_per_lane,
                         out_fp32=True, schedule=seg_per_lane)
            for l in (0, 1)
        ]
        dx_ref = (roots[0] + roots[1]).to(torch.bfloat16)
        for cn in (None, 1, 2):
            base = seg8_gemm_mn_lanes(a, w, lanes=2, seg_per_lane=seg_per_lane, combine=False,
                                      cluster_m=1, cluster_n=cn)
            part = seg8_gemm_mn_lanes(a, w, lanes=2, seg_per_lane=seg_per_lane, combine=False,
                                      cluster_n=cn, trim=True)
            assert part.shape == (2, m, n) and part.dtype == torch.float32
            assert torch.equal(_bits(part), _bits(base)), cn
            assert torch.equal(_bits(part[0]), _bits(roots[0])), cn
            assert torch.equal(_bits(part[1]), _bits(roots[1])), cn
            dx = seg8_gemm_mn_lanes(a, w, lanes=2, seg_per_lane=seg_per_lane, combine=True,
                                    cluster_n=cn, trim=True)
            assert dx.shape == (m, n) and dx.dtype == torch.bfloat16
            assert torch.equal(_bits(dx), _bits(dx_ref)), cn
        with pytest.raises(ValueError):  # the trimmed instances are cluster_m = 1 only
            seg8_gemm_mn_lanes(a, w, lanes=2, seg_per_lane=seg_per_lane, combine=True,
                               cluster_m=2, trim=True)


@needs_sm90
@pytest.mark.parametrize(
    "a_mn,m,n,k,segments",
    [
        (False, 2050, 520, 1024, 8),  # dX, FP32 roots: partial last M-tile (64-row half empty)
        (False, 2048, 264, 2048, 4),  # dX of a TP2 rank: odd N-tile count (padding CTA)
        (True, 2048, 264, 512, 8),    # dW: 1 k-tile per segment, odd N-tile count
        (True, 2304, 384, 1024, 8),
    ],
)
def test_mn_major_persistent_tma_store_is_schedule_only(a_mn, m, n, k, segments):
    """The capped persistent grid with the TMA-store epilogue (default for M >= 2048 output rows,
    or ``max_ctas`` -1 / > 0) gives the bytes of one cluster per work item and of the K-major
    call, for every subtree size, both output types and caps that put many items on one CTA."""

    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_gemm_mn, seg8_linear_forward

    a_stored = _rand((k, m) if a_mn else (m, k), seed=m + n + k + 7)
    w_stored = _rand((k, n), seed=m + n + k + 8, scale=k**-0.5)
    a_kmajor = _kmajor_reference_copy(a_stored) if a_mn else a_stored
    w_kmajor = _kmajor_reference_copy(w_stored)
    schedules = [s for s in (8, 4, 2, 1) if s <= segments]
    with torch.no_grad():
        for out_fp32 in (False, True):
            ref = seg8_linear_forward(a_kmajor, w_kmajor, segments=segments, out_fp32=out_fp32)
            for s in schedules:
                one_per_cta = seg8_gemm_mn(a_stored, w_stored, a_mn=a_mn, segments=segments,
                                           out_fp32=out_fp32, schedule=s, cluster_m=1,
                                           max_ctas=0)
                assert torch.equal(_bits(one_per_cta), _bits(ref)), (s, out_fp32)
                for mc in (None, -1, 2, 6, 64):
                    out = seg8_gemm_mn(a_stored, w_stored, a_mn=a_mn, segments=segments,
                                       out_fp32=out_fp32, schedule=s, cluster_m=1, max_ctas=mc)
                    assert out.shape == (m, n)
                    assert torch.equal(_bits(out), _bits(ref)), (s, mc, out_fp32)
                    out2 = seg8_gemm_mn(a_stored, w_stored, a_mn=a_mn, segments=segments,
                                        out_fp32=out_fp32, schedule=s, cluster_m=1, max_ctas=mc)
                    assert torch.equal(_bits(out2), _bits(out)), (s, mc, out_fp32)


@needs_seg8
@pytest.mark.parametrize("tp,n_full", ((1, 2048), (2, 2048), (8, 2560)))
def test_gateup_swiglu_matches_the_strict_composition(tp, n_full):
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_linear_forward
    from rl_engine.backends.extension import _C
    from rl_engine.ops.gemm import seg8_gateup_swiglu as op

    # tp = 8: a 320-wide rank shard, so the up rows of the stacked dW start half-way into a tile.
    t, k = 512, 512
    n = n_full // tp
    x = _rand((t, k), seed=21)
    wg = _rand((n, k), seed=22, scale=k**-0.5)
    wu = _rand((n, k), seed=23, scale=k**-0.5)
    ds = _rand((t, n), seed=24)
    segs = 8 // tp
    with torch.no_grad():
        g, u = seg8_linear_forward(x, wg), seg8_linear_forward(x, wu)
        s_ref = _C.swiglu_forward(g, u)
        dg, du = _C.swiglu_backward(ds, g, u)
        rg = seg8_linear_forward(dg, _kmajor_reference_copy(wg), segments=segs, out_fp32=True)
        ru = seg8_linear_forward(du, _kmajor_reference_copy(wu), segments=segs, out_fp32=True)
        xt = _kmajor_reference_copy(x)
        dwg_ref = seg8_linear_forward(_kmajor_reference_copy(dg), xt)
        dwu_ref = seg8_linear_forward(_kmajor_reference_copy(du), xt)

        wp = op.prepare_weights(wg, wu)
        assert torch.equal(_bits(op.gateup_swiglu(x, wp)), _bits(s_ref))
        s, saved = op.gateup_swiglu_train(x, wp)
        assert torch.equal(_bits(s), _bits(s_ref))
        dx, dw = op.gateup_swiglu_backward(ds, x, wp, saved, tp)
        dwg, dwu = op.unpack_weight_grad(dw)
        assert torch.equal(_bits(dwg), _bits(dwg_ref))
        assert torch.equal(_bits(dwu), _bits(dwu_ref))
        if tp == 1:
            assert torch.equal(_bits(dx), _bits((rg + ru).to(torch.bfloat16)))
        else:
            assert torch.equal(_bits(dx[0]), _bits(rg)) and torch.equal(_bits(dx[1]), _bits(ru))


@needs_seg8
@pytest.mark.parametrize("tp", (1, 2))
def test_gateup_swiglu_large_m_routes_match_the_strict_composition(tp):
    """T = 4608 tokens: the fused inference forward (M >= 4096) and the trimmed dW (72 k-tiles per
    work item) give the bytes of the strict composition, like the T = 512 routes above."""
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_linear_forward
    from rl_engine.backends.extension import _C
    from rl_engine.ops.gemm import seg8_gateup_swiglu as op

    t, k, n = 4608, 512, 2048 // tp
    assert op._forward_route(t, 2 * n) == "fused" and not op._dw_persistent(t)
    x = _rand((t, k), seed=71)
    wg = _rand((n, k), seed=72, scale=k**-0.5)
    wu = _rand((n, k), seed=73, scale=k**-0.5)
    ds = _rand((t, n), seed=74)
    segs = 8 // tp
    with torch.no_grad():
        g, u = seg8_linear_forward(x, wg), seg8_linear_forward(x, wu)
        s_ref = _C.swiglu_forward(g, u)
        dg, du = _C.swiglu_backward(ds, g, u)
        rg = seg8_linear_forward(dg, _kmajor_reference_copy(wg), segments=segs, out_fp32=True)
        ru = seg8_linear_forward(du, _kmajor_reference_copy(wu), segments=segs, out_fp32=True)
        xt = _kmajor_reference_copy(x)
        dwg_ref = seg8_linear_forward(_kmajor_reference_copy(dg), xt)
        dwu_ref = seg8_linear_forward(_kmajor_reference_copy(du), xt)

        wp = op.prepare_weights(wg, wu)
        assert torch.equal(_bits(op.gateup_swiglu(x, wp)), _bits(s_ref))
        s, saved = op.gateup_swiglu_train(x, wp)
        assert torch.equal(_bits(s), _bits(s_ref))
        dx, dw = op.gateup_swiglu_backward(ds, x, wp, saved, tp)
        dwg, dwu = op.unpack_weight_grad(dw)
        assert torch.equal(_bits(dwg), _bits(dwg_ref))
        assert torch.equal(_bits(dwu), _bits(dwu_ref))
        if tp == 1:
            assert torch.equal(_bits(dx), _bits((rg + ru).to(torch.bfloat16)))
        else:
            assert torch.equal(_bits(dx[0]), _bits(rg)) and torch.equal(_bits(dx[1]), _bits(ru))


@needs_seg8
@pytest.mark.parametrize(
    "m,ns,k",
    [
        (1, 512, 512),     # decode: one M-tile, partial subtrees + SwiGLU tree combine
        (8, 256, 1024),
        (64, 320, 512),    # 2 Ns = 640: an odd tile count (padding CTA with cluster_n = 2)
        (129, 384, 512),   # two M-tiles, the second one row
        (300, 192, 1024),
        (1000, 512, 512),  # several items per CTA under the persistent caps below
    ],
)
def test_fused_forward_matches_the_composition_for_every_schedule(m, ns, k):
    """Split-B tile + SwiGLU epilogue / TMA stores == seg8(x, cat[Wg; Wu]) -> F5, raw bits."""

    from rl_engine.backends.cuda.gemm.seg8_gateup_swiglu import seg8_gateup_swiglu_forward
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_linear_forward
    from rl_engine.backends.extension import _C

    x = _rand((m, k), seed=m + ns + k)
    wg = _rand((ns, k), seed=m + ns + k + 1, scale=k**-0.5)
    wu = _rand((ns, k), seed=m + ns + k + 2, scale=k**-0.5)
    w_gu = torch.cat([wg, wu]).contiguous()
    with torch.no_grad():
        gu_ref = seg8_linear_forward(x, w_gu)
        s_ref = _C.swiglu_packed_forward(gu_ref)
        assert torch.equal(_bits(s_ref), _bits(_C.swiglu_forward(gu_ref[:, :ns].contiguous(),
                                                                 gu_ref[:, ns:].contiguous())))
        for per_cta in (8, 4, 2, 1):
            for cn in (1, 2):
                for mc in (None, 0, 2, 6):
                    kw = {"schedule": per_cta, "cluster_n": cn, "max_ctas": mc}
                    s = seg8_gateup_swiglu_forward(x, w_gu, **kw)
                    assert s.shape == (m, ns)
                    assert torch.equal(_bits(s), _bits(s_ref)), kw
                    s_t, gu_t = seg8_gateup_swiglu_forward(x, w_gu, train=True, **kw)
                    assert torch.equal(_bits(s_t), _bits(s_ref)), kw
                    assert torch.equal(_bits(gu_t), _bits(gu_ref)), kw
        # Default schedule, and a CUDA-graph capture + replay (decode shapes are graph-replayed).
        assert torch.equal(_bits(seg8_gateup_swiglu_forward(x, w_gu)), _bits(s_ref))
        static_x = x.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            seg8_gateup_swiglu_forward(static_x, w_gu)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = seg8_gateup_swiglu_forward(static_x, w_gu)
        x2 = _rand((m, k), seed=m + ns + k + 3)
        static_x.copy_(x2)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(out), _bits(seg8_gateup_swiglu_forward(x2, w_gu)))


@needs_seg8
def test_mn_major_fails_closed():
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_gemm_mn

    a = _rand((512, 64), seed=1)
    w = _rand((512, 128), seed=2)
    with pytest.raises(ValueError):
        seg8_gemm_mn(a, w, a_mn=True, b_mn=False)
    with pytest.raises(RuntimeError):
        seg8_gemm_mn(a, w[:, :64], a_mn=True)  # non-contiguous view
    with pytest.raises(ValueError):
        seg8_gemm_mn(a[:448], w[:448], a_mn=True)  # 448 tokens do not split into 8 x 64
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_gemm_trim

    with pytest.raises(ValueError):
        seg8_gemm_trim(a, w, a_mn=True, b_mn=False)
    with pytest.raises(RuntimeError):
        seg8_gemm_trim(a, w[:, :64], a_mn=True, b_mn=True)  # non-contiguous view
    with pytest.raises(RuntimeError):
        seg8_gemm_trim(a, w, a_mn=False, b_mn=False)  # w must be [N, 64] for a [512, 64]
    with pytest.raises(NotImplementedError):
        from rl_engine.ops.gemm import seg8_gateup_swiglu as op

        wp = op.prepare_weights(_rand((64, 512), seed=4), _rand((64, 512), seed=5))
        op.gateup_swiglu(_rand((8, 512), seed=3).requires_grad_(), wp)
    from rl_engine.backends.cuda.gemm.seg8_gateup_swiglu import seg8_gateup_swiglu_forward

    with pytest.raises(RuntimeError):  # Ns = 96 is not a multiple of 64
        seg8_gateup_swiglu_forward(_rand((8, 512), seed=6), _rand((192, 512), seed=7))
    with pytest.raises(ValueError):  # K = 448 does not split into 8 segments of 64
        seg8_gateup_swiglu_forward(_rand((8, 448), seed=8), _rand((128, 448), seed=9))


# --------------------------------------------------------------------------------------------
# Decode tail: one-warpgroup seg8 instance + fused tree-top / F5 kernel
# --------------------------------------------------------------------------------------------


def test_decode_shapes_take_the_partial_tree_route_and_prefill_does_not():
    """CPU: the route is a static function of (M, 2N); Muse gate/up decode (TP1 / TP2) leaves z = 2
    subtree roots, prefill folds the whole tree in the CTA (the unchanged composition)."""
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import select_per_cta
    from rl_engine.contracts.operators import seg8_gemm as contract

    for n2 in (2 * 19968, 2 * 9984):
        for m in (1, 8, 64):
            assert select_per_cta(m, n2, contract.SEGMENTS) == 4
        for m in (2048, 8192):
            assert select_per_cta(m, n2, contract.SEGMENTS) == contract.SEGMENTS


def test_one_warpgroup_stage_counts_fit_shared_memory():
    """CPU mirror of the kernel's static_assert: 24 KB stages (64-row A + 128-row W, 64 K each)."""
    from rl_engine.contracts.operators import seg8_gemm as contract

    stage = (contract.ONE_WG_MAX_M + contract.TILE_N) * contract.TILE_K * 2
    assert stage == 24 * 1024
    for cnt, stages in contract.STAGES_ONE_WG.items():
        fold = 256 * 64 * 4 if cnt == 8 else 0
        assert stages * stage + fold + 16 * stages + 1024 <= 227 * 1024
        # The seg8gu translation unit's two-warpgroup stage counts (seg8_gateup_base_sm90.cuh
        # stages_for, from kernel/seg8-gemm 0098f8ef); gen2/seg8's contract module carries the
        # 43061265 schedule's own table.
        assert stages >= {8: 5, 4: 7, 2: 7, 1: 7}[cnt]


def _canonical_top(part: torch.Tensor) -> torch.Tensor:
    """Top of the canonical tree over z FP32 roots (balanced pairwise, FP32)."""

    while part.size(0) > 1:
        part = part[0::2] + part[1::2]
    return part[0]


@needs_sm90
@pytest.mark.parametrize("m", (1, 8, 63, 64, 65, 130))
def test_one_warpgroup_instance_gives_the_two_warpgroup_bytes(m):
    """M <= 64 runs one consumer warpgroup (64-row A box); its rows equal the same rows of a
    two-warpgroup launch (M = 300) for every subtree size and both output types."""
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_linear_forward

    k, n = 1024, 392
    a = _rand((300, k), seed=31)
    w = _rand((n, k), seed=32, scale=k**-0.5)
    with torch.no_grad():
        for out_fp32 in (False, True):
            for s in (8, 4, 2, 1):
                full = seg8_linear_forward(a, w, schedule=s, out_fp32=out_fp32, cluster_m=1,
                                           cluster_n=1)
                part = seg8_linear_forward(a[:m].contiguous(), w, schedule=s, out_fp32=out_fp32)
                assert torch.equal(_bits(part), _bits(full[:m])), (s, out_fp32)


@needs_sm90
@pytest.mark.parametrize("m", (1, 64, 200))
def test_partials_fold_to_the_seg8_root(m):
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_gemm_partials, seg8_linear_forward

    k, n = 2048, 264
    a = _rand((m, k), seed=41 + m)
    w = _rand((n, k), seed=42, scale=k**-0.5)
    with torch.no_grad():
        root = seg8_linear_forward(a, w, out_fp32=True)
        for per_cta in (1, 2, 4, 8):
            part = seg8_gemm_partials(a, w, per_cta=per_cta, cluster_m=1)
            assert part.shape == (8 // per_cta, m, n) and part.dtype == torch.float32
            assert torch.equal(_bits(_canonical_top(part)), _bits(root)), per_cta


@needs_sm90
@pytest.mark.parametrize("m,h", [(1, 1024), (8, 1024), (64, 520), (87, 136)])
def test_tree_combine_swiglu_equals_combine_then_f5(m, h):
    """s of the fused tail == swiglu_packed_forward(bf16 tree root), z = 2, 4, 8, including
    signed zeros, infinities and NaN roots (raw bits)."""
    from rl_engine.backends.cuda.gemm.seg8_gateup_swiglu import seg8_tree_combine_swiglu
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_gemm_partials, seg8_linear_forward
    from rl_engine.backends.extension import _C

    k = 1024
    x = _rand((m, k), seed=51 + m)
    w_gu = _rand((2 * h, k), seed=52, scale=k**-0.5)
    with torch.no_grad():
        gu = seg8_linear_forward(x, w_gu)
        s_ref = _C.swiglu_packed_forward(gu)
        for per_cta in (1, 2, 4):
            part = seg8_gemm_partials(x, w_gu, per_cta=per_cta, cluster_m=1)
            assert torch.equal(_bits(seg8_tree_combine_swiglu(part)), _bits(s_ref)), per_cta
        # Special values straight into the roots: the reference path is the bf16 tree root + F5.
        part = seg8_gemm_partials(x, w_gu, per_cta=4, cluster_m=1)
        specials = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan"), 88.0, -88.0,
                                 1e-40, -1e-40, 3.0e38], device="cuda")
        flat = part.view(2, -1)
        idx = torch.arange(specials.numel(), device="cuda") * 7
        flat[0, idx] = specials
        flat[1, idx] = -0.0
        flat[0, idx + h] = specials.flip(0)
        root = _canonical_top(part).to(torch.bfloat16)
        assert torch.equal(_bits(seg8_tree_combine_swiglu(part)),
                           _bits(_C.swiglu_packed_forward(root)))


@needs_seg8
@pytest.mark.parametrize("tp", (1, 2))
def test_decode_forward_matches_the_composition_and_replays_in_a_graph(tp):
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_linear_forward
    from rl_engine.backends.extension import _C
    from rl_engine.ops.gemm import seg8_gateup_swiglu as op

    k, n = 1024, 2048 // tp
    x = _rand((256, k), seed=61)
    wg = _rand((n, k), seed=62, scale=k**-0.5)
    wu = _rand((n, k), seed=63, scale=k**-0.5)
    wp = op.prepare_weights(wg, wu)
    with torch.no_grad():
        s_ref = _C.swiglu_forward(seg8_linear_forward(x, wg), seg8_linear_forward(x, wu))
        for m in (1, 8, 64, 87):
            assert torch.equal(_bits(op.gateup_swiglu(x[:m].contiguous(), wp)), _bits(s_ref[:m]))
        for m in (1, 8, 64):
            static_x = x[:m].clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                op.gateup_swiglu(static_x, wp)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = op.gateup_swiglu(static_x, wp)
            static_x.copy_(x[100:100 + m])
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(_bits(out), _bits(s_ref[100:100 + m]))


def _kernels(fn) -> str:
    """The names of the CUDA kernels that ``fn`` launches."""

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return " ".join(e.name for e in prof.events())


@needs_sm100
@pytest.mark.parametrize("k", (512, 1024))
@pytest.mark.parametrize("groups", (1, 2, 3, 16, 17))
def test_column_schedule_gives_the_bytes_of_the_runs(groups, k):
    """9 to 64 rows whose columns divide evenly over the SMs: every CTA folds its own trees. The
    bytes are those of the simulated reference and of the run schedule, with and without the promise
    of constant weights, for finite, wide, signed-zero and special inputs, and in a replayed graph.
    """

    from rl_engine.backends.cuda.gemm import seg8_sm100
    from rl_engine.backends.extension import _C
    from rl_engine.reference.gemm.seg8_fp32 import seg8_reference_linear

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    ns = 8 * groups * sms // 64 * 64  # 8 * groups columns per CTA; the last CTA may own fewer
    w = _rand((2 * ns, k), seed=groups + k, scale=k**-0.5)

    def column(x, constant=False):
        if not constant:
            return seg8_sm100.gateup_swiglu_forward(x, w, train=False)[0]
        with seg8_sm100.constant_weights():
            return seg8_sm100.gateup_swiglu_forward(x, w, train=False)[0]

    base = _rand((64, k), seed=groups + k + 1)
    wide = base * torch.exp2(torch.arange(64, device="cuda") % 41 - 20).to(base.dtype)[:, None]
    zeros = torch.where(base > 0, base, torch.zeros_like(base) * base.sign())
    special = base.clone()
    special[3, 5], special[20, 7], special[41, 9] = float("inf"), float("nan"), -float("inf")
    with torch.no_grad():
        assert "seg8_sm100_column_kernel" in _kernels(lambda: column(base))
        for m in (1, 8, 65):
            assert "seg8_sm100_column_kernel" not in _kernels(
                lambda: column(_rand((m, k), seed=m)))  # noqa: B023
        for x in (base, wide, zeros, special):
            for m in (9, 16, 17, 33, 48, 63, 64):
                part = x[:m].contiguous()
                ref = _C.swiglu_packed_forward(seg8_reference_linear(part, w))
                runs = seg8_sm100.gateup_swiglu_forward(part, w, train=False, schedule=1)[0]
                assert torch.equal(_bits(runs), _bits(ref))
                assert torch.equal(_bits(column(part)), _bits(ref))
                assert torch.equal(_bits(column(part, constant=True)), _bits(ref))
        static_x = base.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = column(static_x, constant=True)
        for x in (wide, base):
            static_x.copy_(x)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(_bits(out), _bits(column(x)))


@needs_sm90
def test_tree_combine_swiglu_fails_closed():
    from rl_engine.backends.cuda.gemm.seg8_gateup_swiglu import seg8_tree_combine_swiglu

    good = torch.zeros(2, 4, 32, device="cuda")
    assert seg8_tree_combine_swiglu(good).shape == (4, 16)
    for bad in (torch.zeros(3, 4, 32, device="cuda"),          # z must be 2, 4 or 8
                torch.zeros(2, 4, 24, device="cuda"),          # H = 12 is not a multiple of 8
                torch.zeros(2, 4, 32, device="cuda").half(),   # FP32 roots only
                torch.zeros(2, 32, 4, device="cuda").transpose(1, 2)):  # contiguous only
        with pytest.raises(RuntimeError):
            seg8_tree_combine_swiglu(bad)


# --------------------------------------------------------------------------------------------
# Token tail (T not a multiple of 512): dW zero-pad rule, every other launch row-independent
# --------------------------------------------------------------------------------------------


def test_token_tail_k_total():
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import token_tail_k_total

    assert [token_tail_k_total(t) for t in (1, 511, 512, 513, 2047, 2049, 8191)] == [
        512, 512, 512, 1024, 2048, 2560, 8192]
    assert token_tail_k_total(700, 4) == 768
    with pytest.raises(ValueError):
        token_tail_k_total(0)


def _zero_pad_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    """Reference operand only: ``t`` with zero rows appended up to ``rows`` (never the strict path)."""

    out = torch.zeros(rows, t.size(1), dtype=t.dtype, device=t.device)
    out[: t.size(0)] = t
    return out


@needs_seg8
@pytest.mark.parametrize("t", (1, 63, 511, 513, 700, 2049))
@pytest.mark.parametrize("persistent", (True, False))
def test_mn_tail_k_total_equals_the_zero_padded_call(t, persistent):
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import (
        seg8_gemm_mn,
        seg8_gemm_trim,
        seg8_linear_forward,
        token_tail_k_total,
    )

    m, n = 264, 384
    kt = token_tail_k_total(t)
    a = _rand((t, m), seed=81)   # dgu-like [T, M], read MN-major as A^T
    w = _rand((t, n), seed=82)   # x-like [T, N], read MN-major as B
    with torch.no_grad():
        ref = seg8_linear_forward(_kmajor_reference_copy(_zero_pad_rows(a, kt)),
                                  _kmajor_reference_copy(_zero_pad_rows(w, kt)))
        if persistent:
            # single subtree on 1 x 2 clusters: the persistent TMA-store grid (the op's dW route
            # for T_pad <= 4096)
            out = seg8_gemm_mn(a, w, a_mn=True, schedule=8, cluster_m=1, cluster_n=2,
                               max_ctas=-1, k_total=kt)
        else:
            out = seg8_gemm_trim(a, w, a_mn=True, b_mn=True, k_total=kt)
        assert torch.equal(_bits(out), _bits(ref))
        for pc in (1, 2, 4, 8):
            out = seg8_gemm_mn(a, w, a_mn=True, schedule=pc, k_total=kt)
            assert torch.equal(_bits(out), _bits(ref))


@needs_seg8
def test_mn_tail_k_total_fails_closed():
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_gemm_mn, seg8_gemm_trim

    a, w = _rand((700, 264), seed=83), _rand((700, 384), seed=84)
    with pytest.raises(ValueError):
        seg8_gemm_mn(a, w, a_mn=True)                    # no tail rule asked for: v1 refuses
    with pytest.raises(ValueError):
        seg8_gemm_mn(a, w, a_mn=True, k_total=1536)      # not round_up(700, 512)
    with pytest.raises(ValueError):
        seg8_gemm_trim(_rand((264, 700), seed=85), w, b_mn=True, k_total=1024)  # dX mode: no tail
    with pytest.raises(RuntimeError):
        from rl_engine.backends.extension import _C

        a = _rand((264, 700), seed=86)  # an [M, K] operand has no token tail
        if strict_major() == 10:
            _C.seg8_gemm_sm100(a, w, 8, a_mn=False, b_mn=True, k_total=1024)
        else:
            _C.seg8_gemm_sm90_mn(a, w, False, True, 8, 8, False, k_total=1024)


@needs_seg8
@pytest.mark.parametrize("tp", (1, 2))
@pytest.mark.parametrize("t", (1, 511, 513, 700, 2049))
def test_gateup_swiglu_token_tail_matches_the_padded_composition(tp, t):
    """Any T: s / gu / dX rows equal the rows of the full-tile (T_pad) call; dW equals the strict
    composition on zero-padded tokens (the tail rule); the full-tile call itself equals the
    strict composition (tests above)."""
    from rl_engine.backends.cuda.gemm.seg8gu_gemm import seg8_linear_forward, token_tail_k_total
    from rl_engine.backends.extension import _C
    from rl_engine.ops.gemm import seg8_gateup_swiglu as op

    k, n = 512, 1024 // tp
    kt = token_tail_k_total(t)
    x_full = _rand((kt, k), seed=91)
    ds_full = _rand((kt, n), seed=92)
    wg = _rand((n, k), seed=93, scale=k**-0.5)
    wu = _rand((n, k), seed=94, scale=k**-0.5)
    wp = op.prepare_weights(wg, wu)
    x, ds = x_full[:t].contiguous(), ds_full[:t].contiguous()
    with torch.no_grad():
        s_full = op.gateup_swiglu(x_full, wp)
        st_full, gu_full = op.gateup_swiglu_train(x_full, wp)
        dx_full, _ = op.gateup_swiglu_backward(ds_full, x_full, wp, gu_full, tp)
        assert torch.equal(_bits(op.gateup_swiglu(x, wp)), _bits(s_full[:t]))
        s, saved = op.gateup_swiglu_train(x, wp)
        assert torch.equal(_bits(s), _bits(st_full[:t]))
        assert torch.equal(_bits(saved), _bits(gu_full[:t]))
        dx, dw = op.gateup_swiglu_backward(ds, x, wp, saved, tp)
        if tp == 1:
            assert torch.equal(_bits(dx), _bits(dx_full[:t]))
        else:
            assert torch.equal(_bits(dx[0]), _bits(dx_full[0][:t]))
            assert torch.equal(_bits(dx[1]), _bits(dx_full[1][:t]))
        g, u = seg8_linear_forward(x, wg), seg8_linear_forward(x, wu)
        dg, du = _C.swiglu_backward(ds, g, u)
        xt = _kmajor_reference_copy(_zero_pad_rows(x, kt))
        dwg_ref = seg8_linear_forward(_kmajor_reference_copy(_zero_pad_rows(dg, kt)), xt)
        dwu_ref = seg8_linear_forward(_kmajor_reference_copy(_zero_pad_rows(du, kt)), xt)
        dwg, dwu = op.unpack_weight_grad(dw)
        assert torch.equal(_bits(dwg), _bits(dwg_ref))
        assert torch.equal(_bits(dwu), _bits(dwu_ref))
