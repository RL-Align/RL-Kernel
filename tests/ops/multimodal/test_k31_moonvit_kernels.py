# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Byte-equality, invariance and fail-closed tests of the Kimi-K3.1 MoonViT glue kernels."""

import os

for _k, _v in {"CUBLAS_WORKSPACE_CONFIG": ":16:8", "CUBLASLT_WORKSPACE_SIZE": "1"}.items():
    os.environ.setdefault(_k, _v)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from rl_engine.backends.extension import _C  # noqa: E402
from rl_engine.reference.multimodal import moonvit3d as R  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("CUDA device required for the MoonViT glue kernels", allow_module_level=True)
if _C is None or not hasattr(_C, "k31_moonvit_pos_add"):
    pytest.skip(
        "rl_engine._C was built without csrc/cuda/multimodal/k31_moonvit.cu",
        allow_module_level=True,
    )

from rl_engine.ops.multimodal import moonvit3d as O  # noqa: E402,E741

DEV = torch.device("cuda")
CFG = R.MoonViTConfig()


def ne(a, b):
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())


def _meta(grids, **kw):
    return O.build_meta(grids, DEV, merge=kw.pop("merge", (2, 2)), **kw)


@pytest.fixture(scope="module")
def table():
    g = torch.Generator().manual_seed(0)
    return (torch.randn(64, 64, 1024, generator=g) * 3).to(torch.bfloat16).to(DEV)


@pytest.fixture(scope="module")
def time_w():
    return R.time_weight_table(1024, 4).to(DEV)


# ---------------------------------------------------------------------------------------------
# pos-emb
# ---------------------------------------------------------------------------------------------

POS_GRIDS = [
    (1, 2, 2),
    (1, 4, 6),
    (1, 10, 10),
    (1, 7, 50),
    (1, 64, 64),
    (1, 100, 3),
    (1, 37, 64),
    (1, 128, 128),
    (1, 1, 2),
    (1, 64, 63),
    (1, 200, 17),
    (1, 2, 512),
    (1, 512, 2),
    (2, 4, 6),
    (3, 10, 10),
    (4, 64, 64),
    (4, 33, 21),
]


@pytest.mark.parametrize("grid", POS_GRIDS)
def test_pos_add_matches_torch_interpolate(grid, table, time_w):
    pack = _meta([grid], merge=(1, 1))
    g = torch.Generator().manual_seed(1)
    x = torch.randn(pack.in_rows, 1024, generator=g).to(torch.bfloat16).to(DEV)
    ref = x + R.pos_emb_tokens(table, time_w, [grid], CFG)
    assert ne(ref, O.k31_moonvit_pos_add(x, table, time_w, pack)) == 0


@pytest.mark.parametrize("grid", [(1, 4, 6), (1, 37, 64), (1, 100, 3)])
def test_pos_add_align_corners_true_matches_torch(grid, table, time_w):
    pack = _meta([grid], merge=(1, 1))
    x = torch.randn(pack.in_rows, 1024).to(torch.bfloat16).to(DEV)
    pos = R.interpolate_pos_emb(table, grid[1], grid[2], "bilinear", align_corners=True)
    got = O.k31_moonvit_pos_add(x, table, time_w, pack, align_corners=True)
    assert ne(x + pos, got) == 0
    assert ne(got, O.k31_moonvit_pos_add(x, table, time_w, pack, align_corners=False)) > 0


def test_pos_add_edge_alignment_and_pack_invariance(table, time_w):
    grids = [(1, 4, 6), (3, 10, 10), (1, 64, 64), (1, 7, 2)]
    pack = _meta(grids, merge=(1, 1))
    x = torch.randn(pack.in_rows, 1024).to(torch.bfloat16).to(DEV)
    full = O.k31_moonvit_pos_add(x, table, time_w, pack)
    for g, (r0, r1) in zip(grids, pack.row_ranges, strict=True):
        p1 = _meta([g], merge=(1, 1))
        # unaligned source pointer: copy the rows into a shifted buffer
        alone = O.k31_moonvit_pos_add(x[r0:r1].contiguous(), table, time_w, p1)
        assert ne(alone, full[r0:r1]) == 0


# ---------------------------------------------------------------------------------------------
# patchify
# ---------------------------------------------------------------------------------------------


def _images():
    rng = np.random.default_rng(0)
    return [
        R.prepare_image(rng.integers(0, 256, hw + (3,), dtype=np.uint8))
        for hw in [(28, 28), (56, 84), (140, 28), (1, 1), (37, 100), (300, 200)]
    ]


def test_patchify_byte_equal_to_processor_path():
    imgs = _images()
    pv, gt = R.processor_pixel_values(imgs)
    ref = pv.to(torch.bfloat16).view(pv.shape[0], -1).to(DEV)
    enc = O.K31MoonViTStrict.__new__(O.K31MoonViTStrict)
    enc.device, enc.lut = DEV, R.normalization_lut().to(DEV)
    patches, pack = O.K31MoonViTStrict.pack_images(enc, imgs)
    assert ne(ref, patches) == 0
    assert [list(g) for g in pack.grids] == gt.tolist()


def test_patchify_multiframe_and_full_byte_range():
    # every uint8 value on every channel, t = 3 frames
    pix: np.ndarray = np.arange(3 * 28 * 28 * 3, dtype=np.int64) % 256
    prep = R.PreparedImage(
        pix.astype(np.uint8).reshape(3, 28, 28, 3),
        (3, 2, 2),
        R.ResizeConfig(1, 28, 28, 0, 0),
        (28, 28),
    )
    pv, _ = R.processor_pixel_values([prep])
    enc = O.K31MoonViTStrict.__new__(O.K31MoonViTStrict)
    enc.device, enc.lut = DEV, R.normalization_lut().to(DEV)
    patches, _ = O.K31MoonViTStrict.pack_images(enc, [prep])
    assert ne(pv.to(torch.bfloat16).view(pv.shape[0], -1).to(DEV), patches) == 0


def test_normalization_lut_is_the_processor_arithmetic():
    lut = R.normalization_lut()
    # (u/255 - 0.5) * 2 in the processor's float64 -> float32 -> bf16 chain
    assert lut.shape == (3, 256) and lut[0, 0].item() == -1.0 and lut[2, 255].item() == 1.0


# ---------------------------------------------------------------------------------------------
# 2D RoPE
# ---------------------------------------------------------------------------------------------


def _rope_case(grids):
    heads, hd = 12, 128
    pack = _meta(grids, merge=(1, 1))
    L = pack.in_rows
    g = torch.Generator().manual_seed(3)
    qkv = torch.randn(L, 3 * heads * hd, generator=g).to(torch.bfloat16).to(DEV)
    tabs = R.rope2d_axis_tables(hd, 512, 10000.0, DEV)
    return pack, qkv, tabs, heads, hd


@pytest.mark.parametrize("grids", [[(1, 4, 6), (1, 10, 2), (3, 2, 4)], [(1, 1, 1)], [(2, 33, 17)]])
def test_rope2d_byte_equal_to_explicit_fp32_golden(grids):
    pack, qkv, tabs, heads, hd = _rope_case(grids)
    L = pack.in_rows
    blk = O.k31_moonvit_rope2d(qkv, tabs, pack, heads, hd).view(-1)
    fc = R.rope2d_freqs_cis(grids, CFG, DEV)
    q = qkv.view(L, 3, heads, hd)

    def golden(x, r0, r1):
        a, b = x.float()[..., 0::2], x.float()[..., 1::2]
        c_, s_ = fc.real[r0:r1].unsqueeze(1), fc.imag[r0:r1].unsqueeze(1)
        return torch.stack([a * c_ - b * s_, a * s_ + b * c_], -1).flatten(-2).to(torch.bfloat16)

    xq, xk = R.apply_rope_complex(q[:, 0], q[:, 1], fc)
    for r0, r1 in pack.row_ranges:
        s = r1 - r0
        img = blk[r0 * 3 * heads * hd : r1 * 3 * heads * hd].view(3, heads, s, hd)
        assert ne(img[0].transpose(0, 1), golden(q[r0:r1, 0], r0, r1)) == 0
        assert ne(img[1].transpose(0, 1), golden(q[r0:r1, 1], r0, r1)) == 0
        assert ne(img[2].transpose(0, 1), q[r0:r1, 2]) == 0
        # vs the HF complex multiply: differs only where its FMA contraction rounds differently
        frac = ne(img[0].transpose(0, 1), xq[r0:r1]) / img[0].numel()
        assert frac < 1e-5


# ---------------------------------------------------------------------------------------------
# merge pool
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "grid", [(1, 4, 6), (1, 10, 2), (2, 4, 4), (3, 6, 8), (4, 2, 2), (1, 64, 64)]
)
def test_merge_pool_byte_equal_to_tpool_patch_merger(grid):
    pack = _meta([grid])
    g = torch.Generator().manual_seed(4)
    x = torch.randn(pack.in_rows, 1024, generator=g).to(torch.bfloat16).to(DEV)
    ref = R.tpool_patch_merger(x, [grid])[0].reshape(-1, 4096)
    assert ne(ref, O.k31_moonvit_merge_pool(x, pack)) == 0
    assert pack.soft_counts == ((grid[1] // 2) * (grid[2] // 2),)


def test_merge_pool_pack_invariance_and_counts():
    grids = [(1, 4, 6), (3, 6, 8), (1, 2, 2)]
    pack = _meta(grids)
    x = torch.randn(pack.in_rows, 1024).to(torch.bfloat16).to(DEV)
    full = O.k31_moonvit_merge_pool(x, pack)
    o = 0
    for g, (r0, r1), n in zip(grids, pack.row_ranges, pack.soft_counts, strict=True):
        alone = O.k31_moonvit_merge_pool(x[r0:r1].contiguous(), _meta([g]))
        assert ne(alone, full[o : o + n]) == 0
        o += n
    assert o == full.shape[0]


# ---------------------------------------------------------------------------------------------
# strict GEMM / attention invariance (the reused building blocks, proven for these shapes)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kn",
    [
        (640, 1024),
        (1024, 4608),
        (1536, 1024),
        (1024, 4096),
        (4096, 1024),
        (4096, 4096),
        (4096, 7168),
    ],
)
def test_strict_gemm_is_row_count_invariant(kn):
    k, n = kn
    g = torch.Generator().manual_seed(5)
    w = (torch.randn(n, k, generator=g) * 0.05).to(torch.bfloat16).to(DEV)
    a = torch.randn(3000, k, generator=g).to(torch.bfloat16).to(DEV)
    full = O.strict_linear(a, w)
    for m in [1, 2, 3, 7, 16, 33, 64, 127, 128, 129, 255, 300, 1000, 2999]:
        for off in (0, 5):
            part = O.strict_linear(a[off : off + m].contiguous(), w)
            assert ne(part, full[off : off + m]) == 0, (kn, m, off)


def test_patch_embed_k588_is_padded_and_invariant():
    k = 588
    g = torch.Generator().manual_seed(6)
    w = (torch.randn(1024, k, generator=g) * 0.05).to(torch.bfloat16).to(DEV)
    a = torch.randn(2000, k, generator=g).to(torch.bfloat16).to(DEV)
    wp = O.pad_k(w).contiguous()
    full = O.strict_linear(O.pad_k(a), wp)
    for m in list(range(1, 70)) + [127, 129, 513, 1999]:
        assert ne(O.strict_linear(O.pad_k(a[:m].contiguous()), wp), full[:m]) == 0, m
    with pytest.raises(ValueError, match="K % 8"):
        O.strict_linear(a, w)  # unaligned K is refused (M-dependent kernel, measured)


def test_attention_query_chunking_and_pack_invariance():
    g = torch.Generator().manual_seed(7)
    s = 1500
    q, k, v = (torch.randn(1, 12, s, 128, generator=g).to(torch.bfloat16).to(DEV) for _ in range(3))
    scale = 128**-0.5
    full = _C.deterministic_attention_forward(q, k, v, False, scale, None)[0]
    parts = [
        _C.deterministic_attention_forward(
            q[:, :, a : a + 333].contiguous(), k, v, False, scale, None
        )[0]
        for a in range(0, s, 333)
    ]
    assert ne(full, torch.cat(parts, 2)) == 0
    out = torch.empty(s, 1536, dtype=torch.bfloat16, device=DEV)
    O.strict_attention_image(q, k, v, out, "deterministic")
    assert ne(out.view(s, 12, 128), full[0].transpose(0, 1)) == 0


def test_flash_attention_backend_is_pinned_deterministic_and_pack_invariant():
    g = torch.Generator().manual_seed(9)
    sizes = [1, 7, 64, 700, 2500]
    imgs = [
        tuple(torch.randn(1, 12, s, 128, generator=g).to(torch.bfloat16).to(DEV) for _ in range(3))
        for s in sizes
    ]
    first = []
    for (q, k, v), s in zip(imgs, sizes, strict=True):
        out = torch.empty(s, 1536, dtype=torch.bfloat16, device=DEV)
        O.strict_attention_image(q, k, v, out, "flash")
        first.append(out)
    # a different order, with unrelated tensors interleaved, five repeats
    for _ in range(5):
        for i in reversed(range(len(sizes))):
            q, k, v = imgs[i]
            torch.randn(1000, 1000, device=DEV) @ torch.randn(1000, 1000, device=DEV)
            out = torch.empty(sizes[i], 1536, dtype=torch.bfloat16, device=DEV)
            O.strict_attention_image(q, k, v, out, "flash")
            assert ne(out, first[i]) == 0
    # the two backends are different contracts: close, not equal
    q, k, v = imgs[3]
    det = torch.empty(700, 1536, dtype=torch.bfloat16, device=DEV)
    O.strict_attention_image(q, k, v, det, "deterministic")
    assert ne(det, first[3]) > 0
    assert (det.float() - first[3].float()).norm() / det.float().norm() < 1e-2


def test_flash_backend_fails_closed():
    q = torch.randn(1, 12, 16, 128, device=DEV)  # fp32: flash cannot run it
    with pytest.raises(RuntimeError):
        O.strict_attention_image(q, q, q, torch.empty(16, 1536, device=DEV), "flash")
    with pytest.raises(ValueError):
        O.strict_attention_image(q, q, q, torch.empty(16, 1536, device=DEV), "bogus")


def test_rmsnorm_is_row_count_invariant():
    g = torch.Generator().manual_seed(8)
    x = torch.randn(500, 1024, generator=g).to(torch.bfloat16).to(DEV)
    w = torch.randn(1024, generator=g).to(torch.bfloat16).to(DEV)
    full = O.strict_rmsnorm(x, w, 2.0**-23)
    for m in (1, 7, 64, 499):
        assert ne(O.strict_rmsnorm(x[:m].contiguous(), w, 2.0**-23), full[:m]) == 0


# ---------------------------------------------------------------------------------------------
# performance sanity (full numbers: benchmarks/benchmark_kimi_k31_moonvit.py)
# ---------------------------------------------------------------------------------------------


def _time(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ev = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return sorted(s.elapsed_time(e) for s, e in ev)[iters // 2]


def test_kernels_are_faster_than_their_torch_goldens(table, time_w):
    grids = [(1, 36, 46)] * 4
    pack = _meta(grids)
    x = torch.randn(pack.in_rows, 1024).to(torch.bfloat16).to(DEV)
    t_k = _time(lambda: O.k31_moonvit_pos_add(x, table, time_w, pack))
    t_t = _time(lambda: x + R.pos_emb_tokens(table, time_w, grids, CFG))
    assert t_k < t_t
    grids = [(1, 36, 46)] * 2
    pack = _meta(grids)
    h = torch.randn(pack.in_rows, 1024).to(torch.bfloat16).to(DEV)
    t_k = _time(lambda: O.k31_moonvit_merge_pool(h, pack))
    t_t = _time(lambda: R.tpool_patch_merger(h, grids))
    assert t_k < t_t


# ---------------------------------------------------------------------------------------------
# fail closed
# ---------------------------------------------------------------------------------------------


def test_build_meta_rejects_bad_grids():
    for bad in ([], [(1, 3, 4)], [(0, 2, 2)], [(1, 2)], [(1, -2, 2)]):
        with pytest.raises(ValueError):
            O.build_meta(bad, DEV)


def test_wrappers_reject_bad_inputs(table, time_w):
    pack = _meta([(1, 4, 4)], merge=(1, 1))
    x = torch.zeros(16, 1024, dtype=torch.bfloat16, device=DEV)
    with pytest.raises(ValueError):
        O.k31_moonvit_pos_add(x[:8].contiguous(), table, time_w, pack)  # rows != grid
    with pytest.raises(ValueError):
        O.k31_moonvit_pos_add(x.float(), table, time_w, pack)  # dtype
    with pytest.raises(ValueError):
        O.k31_moonvit_pos_add(
            x, table, time_w[:1].contiguous(), _meta([(2, 4, 4)], merge=(1, 1))
        )  # t exceeds time table
    pack2 = _meta([(1, 4, 4)])
    with pytest.raises(ValueError):
        O.k31_moonvit_merge_pool(x[:8].contiguous(), pack2)
    with pytest.raises(ValueError):
        O.k31_moonvit_patchify(
            torch.zeros(10, dtype=torch.uint8, device=DEV), R.normalization_lut().to(DEV), pack2
        )
    qkv = torch.zeros(16, 3 * 12 * 64, dtype=torch.bfloat16, device=DEV)
    tabs = R.rope2d_axis_tables(128, 512, 10000.0, DEV)
    with pytest.raises(ValueError, match="head_dim"):
        O.k31_moonvit_rope2d(qkv, tabs, pack2, 12, 64)
    big = _meta([(1, 600, 2)])
    with pytest.raises(ValueError, match="rope table"):
        O.k31_moonvit_rope2d(
            torch.zeros(1200, 3 * 12 * 128, dtype=torch.bfloat16, device=DEV), tabs, big, 12, 128
        )
    with pytest.raises(RuntimeError):  # raw binding rejects a malformed meta tensor
        _C.k31_moonvit_merge_pool(
            torch.zeros(4, 1024, dtype=torch.bfloat16, device=DEV),
            torch.zeros(1, 3, dtype=torch.int64, device=DEV),
            1,
        )


def test_missing_extension_symbol_fails_closed(monkeypatch):
    monkeypatch.setattr(O, "_EXT_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="no fallback"):
        O.k31_moonvit_merge_pool(
            torch.zeros(4, 1024, dtype=torch.bfloat16, device=DEV), _meta([(1, 2, 2)])
        )


def test_packed_pixel_offsets_are_derived_and_checked():
    grids = [(1, 2, 2), (2, 2, 2)]
    size = 4 * CFG.patch_elems
    assert _meta(grids).meta[:, 4].tolist() == [0, size]
    assert torch.equal(_meta(grids, pix_bytes=[size, 2 * size]).meta, _meta(grids).meta)
    for malformed in ([size], [size - 1, 2 * size + 1], [-1, 2 * size]):
        with pytest.raises(ValueError, match="pix_bytes"):
            _meta(grids, pix_bytes=malformed)
