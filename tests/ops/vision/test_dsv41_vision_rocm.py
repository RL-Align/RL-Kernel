# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 vision tower (Triton, ROCm path) against DeepSeek's official reference.

GPU tests skip without CUDA. The kernels are plain Triton: on a ROCm host they are the production
path, on a CUDA host this file checks them before they reach an MI300X. Kernel results are
compared with an FP64 torch reference and with the golden ops (FP32-accumulated BF16 results are
close, not byte-equal, to cuBLAS/SDPA); batch invariance and determinism are byte checks.
"""

import importlib.util
import math
import os

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.deepseek_v41 import image_processor_rocm as ip
from rl_engine.reference.vision import dsv41_vision as gold

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# Path to DeepSeek's inference/image_processor.py (DeepSeek-V4.1-Flash-1017 at revision
# 08c8657f02291e11b6f6b63e0e16014f8e748518); the comparison with it skips when unset.
OFFICIAL_IP = os.environ.get("DSV41_OFFICIAL_IMAGE_PROCESSOR", "")


def bits(t):
    return t.view(torch.int16)


def same(a, b):
    return a.shape == b.shape and torch.equal(bits(a), bits(b))


def rel_err(a, b):
    a, b = a.double(), b.double()
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


def bf(*shape, scale=1.0, seed=0, device="cuda"):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).to(device)


# --------------------------------------------------------------------------- kernels
@cuda
@pytest.mark.parametrize("rows", [1, 7, 300])
def test_rmsnorm(rows):
    from rl_engine.backends.rocm.vision import dsv41_vision_ops as ops

    x = bf(rows, 1024, scale=3.0, seed=1)
    w = (1.0 + bf(1024, scale=0.1, seed=2).float()).cuda()
    out = ops.rmsnorm(x, w)
    xd = x.double()
    ref = (w.double() * (xd * torch.rsqrt(xd.square().mean(-1, keepdim=True) + 1e-6))).bfloat16()
    norm = gold.RMSNorm(1024).cuda()
    norm.weight.data = w
    g = norm(x)
    assert out.dtype == torch.bfloat16
    assert rel_err(out, ref) < 1e-2
    assert rel_err(out, g) < 1e-2
    # a row does not depend on the other rows
    assert same(ops.rmsnorm(x[:1], w), out[:1])


@cuda
def test_rope_matches_golden():
    from rl_engine.backends.rocm.vision import dsv41_vision_ops as ops

    n_h, n_w, heads, d = 5, 7, 16, 64
    n = n_h * n_w
    qkv = bf(n, 3 * heads * d, seed=3)
    cos, sin = ops.vision_cos_sin(n_h, n_w, d // 2, 10000.0, "cuda")
    gc, gs = gold.get_vision_cos_sin(n_h, n_w, d // 2, 10000.0)
    assert torch.equal(cos.cpu(), gc) and torch.equal(sin.cpu(), gs)
    q, k, v = ops.rope_split_qkv(qkv, cos, sin, heads)
    q0, k0, v0 = (t.view(n, heads, d) for t in qkv.chunk(3, dim=-1))
    assert same(q, gold.apply_rotary(q0, cos, sin))
    assert same(k, gold.apply_rotary(k0, cos, sin))
    assert same(v.contiguous(), v0)


def _attn_ref(q, k, v, lens):
    outs, s = [], 0
    for ln in lens:
        qi, ki, vi = (t[s : s + ln].double().transpose(0, 1) for t in (q, k, v))
        p = torch.softmax(qi @ ki.transpose(1, 2) / 8.0, dim=-1)
        outs.append((p @ vi).transpose(0, 1).reshape(ln, -1))
        s += ln
    return torch.cat(outs)


def _cu(lens):
    c = torch.zeros(len(lens) + 1, dtype=torch.int32)
    c[1:] = torch.tensor(lens, dtype=torch.int32).cumsum(0)
    return c.cuda()


@cuda
@pytest.mark.parametrize("lens", [[1], [63, 64, 65], [200, 1, 130]])
def test_attention_vs_fp64_and_sdpa(lens):
    from rl_engine.backends.rocm.vision import dsv41_vision_ops as ops

    n = sum(lens)
    q, k, v = (bf(n, 16, 64, scale=2.0, seed=s) for s in (4, 5, 6))
    out = ops.varlen_attention(q, k, v, _cu(lens), max(lens))
    ref = _attn_ref(q, k, v, lens)
    assert rel_err(out, ref) < 2e-2
    s = 0
    for ln in lens:
        sl = [t[s : s + ln].transpose(0, 1) for t in (q, k, v)]
        o = F.scaled_dot_product_attention(*sl).transpose(0, 1).reshape(ln, -1)
        assert rel_err(out[s : s + ln], o) < 2e-2
        s += ln


@cuda
def test_attention_batch_invariant_and_deterministic():
    from rl_engine.backends.rocm.vision import dsv41_vision_ops as ops

    lens = [97, 300, 5, 64]
    n = sum(lens)
    q, k, v = (bf(n, 16, 64, scale=2.0, seed=s) for s in (7, 8, 9))
    full = ops.varlen_attention(q, k, v, _cu(lens), max(lens))
    assert same(full, ops.varlen_attention(q, k, v, _cu(lens), max(lens)))
    s = 0
    for ln in lens:
        sl = [t[s : s + ln].contiguous() for t in (q, k, v)]
        alone = ops.varlen_attention(*sl, _cu([ln]), ln)
        assert same(alone, full[s : s + ln])
        s += ln


@cuda
def test_long_sequence_attention():
    from rl_engine.backends.rocm.vision import dsv41_vision_ops as ops

    ln = 9300
    q, k, v = (bf(ln, 16, 64, scale=1.0, seed=s) for s in (10, 11, 12))
    out = ops.varlen_attention(q, k, v, _cu([ln]), ln)
    ref = _attn_ref(q[:, :2].contiguous(), k[:, :2].contiguous(), v[:, :2].contiguous(), [ln])
    assert rel_err(out[:, :128], ref) < 2e-2


@cuda
def test_silu_mul_and_gelu_match_golden():
    from rl_engine.backends.rocm.vision import dsv41_vision_ops as ops

    z = bf(33, 2 * 2816, scale=3.0, seed=13)
    gate, up = z.chunk(2, dim=-1)
    ref = F.silu(gate) * up
    assert rel_err(ops.silu_mul(z), ref) < 1e-2
    assert (bits(ops.silu_mul(z)) != bits(ref)).float().mean() < 1e-3
    x = bf(33, 5120, scale=3.0, seed=14)
    got = ops.gelu(x)
    assert rel_err(got, F.gelu(x)) < 1e-2
    assert rel_err(got, F.gelu(x.double())) < 1e-2


@cuda
@pytest.mark.parametrize("m,n,k", [(1, 1024, 588), (50, 3072, 1024), (130, 1024, 2816)])
def test_linear_bias_residual(m, n, k):
    from rl_engine.backends.rocm.vision import dsv41_vision_ops as ops

    x, w = bf(m, k, seed=15), bf(n, k, scale=k**-0.5, seed=16)
    b, res = bf(n, scale=0.5, seed=17), bf(m, n, seed=18)
    ref = x.double() @ w.double().T + b.double()
    out = ops.linear(x, w, b)
    assert rel_err(out, ref) < 1e-2
    assert rel_err(ops.linear(x, w), x.double() @ w.double().T) < 1e-2
    out_r = ops.linear(x, w, b, residual=res)
    assert same(out_r, (out.float() + res.float()).bfloat16())
    assert same(ops.linear(x[:1], w, b), out[:1])


# --------------------------------------------------------------------------- tower
def _args(layers):
    return gold.VisionArgs(vision_n_layers=layers)


def _make(layers, seed=0):
    from rl_engine.models.deepseek_v41.vision_rocm import Dsv41VisionTower

    args = _args(layers)
    state = gold.random_state(args, "cuda", seed=seed)
    return (
        args,
        state,
        Dsv41VisionTower.from_tensors(state, n_layers=layers),
        gold.build_golden(args, state, "cuda"),
    )


def _img(n_h, n_w, seed):
    return bf(n_h * n_w, 3, 14, 14, seed=seed), n_h, n_w


@cuda
def test_one_block_vs_golden():
    _, _, tower, g = _make(1)
    patches, n_h, n_w = _img(6, 8, 20)
    feats = tower.vit([(patches, n_h, n_w)])[0]
    ref = g.vision(patches, n_h, n_w)
    err = rel_err(feats, ref)
    print(f"one block max rel err vs golden: {err:.3e}")
    assert err < 3e-2


@cuda
def test_tower_vs_golden():
    _, _, tower, g = _make(2, seed=1)
    for n_h, n_w, seed in [(6, 9, 21), (8, 5, 22)]:
        patches, _, _ = _img(n_h, n_w, seed)
        out = tower.encode_images([(patches, n_h, n_w)])[0]
        ref = g.encode_image(patches, n_h, n_w)
        assert out.shape == ref.shape == (math.ceil(n_h / 3) * math.ceil(n_w / 3), 5120)
        err = rel_err(out, ref)
        print(f"2-layer tower {n_h}x{n_w} max rel err vs golden: {err:.3e}")
        assert err < 5e-2


@cuda
@pytest.mark.parametrize("grid", [(5, 7), (4, 4), (1, 6), (1, 1), (7, 2), (3, 3), (2, 10)])
def test_grids_and_aligner_padding(grid):
    _, _, tower, g = _make(1, seed=2)
    n_h, n_w = grid
    patches, _, _ = _img(n_h, n_w, 23)
    out = tower.encode_images([(patches, n_h, n_w)])[0]
    ref = g.encode_image(patches, n_h, n_w)
    assert out.shape == ref.shape
    assert rel_err(out, ref) < 5e-2


@cuda
def test_batch_invariance_and_determinism():
    _, _, tower, _ = _make(2, seed=3)
    target = _img(5, 8, 30)
    alone = tower.encode_images([target])[0]
    assert same(alone, tower.encode_images([target])[0])
    others = [_img(7, 4, 31), _img(1, 5, 32), _img(9, 9, 33)]
    for pack in ([others[0]], others[:2], others, [others[2], others[0]]):
        for pos in (0, len(pack)):
            batch = pack[:pos] + [target] + pack[pos:]
            outs = tower.encode_images(batch)
            assert same(outs[pos], alone)
            for o, im in zip(outs, batch, strict=True):
                if im is not target:
                    assert same(o, tower.encode_images([im])[0])


@cuda
def test_from_checkpoint_uses_tensor_api():
    from rl_engine.models.deepseek_v41.vision_rocm import Dsv41VisionTower, tensor_names

    state = gold.random_state(_args(1), "cuda", seed=4)

    class Ckpt:
        def __init__(self):
            self.asked = []

        def tensor(self, name, device="cpu"):
            self.asked.append(name)
            return state[name].to(device)

    ck = Ckpt()
    tower = Dsv41VisionTower.from_checkpoint(ck, "cuda", n_layers=1)
    assert ck.asked == tensor_names(1) and tower.n_layers == 1
    with pytest.raises(ValueError):
        Dsv41VisionTower.from_checkpoint(ck, "cuda", n_layers=33)
    bad = dict(state)
    del bad["aligner.w2.bias"]
    with pytest.raises(ValueError, match="missing"):
        Dsv41VisionTower.from_tensors(bad, n_layers=1)
    bad = dict(state)
    bad["aligner.w2.bias"] = bad["aligner.w2.bias"].float()
    with pytest.raises(TypeError):
        Dsv41VisionTower.from_tensors(bad, n_layers=1)


@cuda
def test_input_validation():
    _, _, tower, _ = _make(1, seed=5)
    patches, n_h, n_w = _img(3, 3, 40)
    with pytest.raises(ValueError):
        tower.encode_images([(patches, 3, 4)])
    with pytest.raises(TypeError):
        tower.encode_images([(patches.float(), 3, 3)])
    with pytest.raises(ValueError):
        tower.encode_images([(patches[:0], 0, 3)])


# --------------------------------------------------------------------------- merge
def _image_input(sample, start, n_h, n_w, seed):
    patches, _, _ = _img(n_h, n_w, seed)
    n_llm_h, n_llm_w = math.ceil(n_h / 3), math.ceil(n_w / 3)
    return ip.ImageInput(sample, start, patches, n_h, n_w, ip.image_token_types(n_llm_h, n_llm_w))


@cuda
def test_merge_placement_exact_and_matches_golden():
    _, _, tower, g = _make(1, seed=6)
    imgs = [
        _image_input(0, 3, 4, 7, 50),
        _image_input(1, 1, 2, 2, 51),
        _image_input(0, 40, 1, 5, 52),
    ]
    base = bf(2, 80, 5120, seed=53)
    h = base.clone()
    out = tower.merge_image_embeddings(h, imgs)
    assert out is h
    ref = base.clone()
    g.merge_image_embeddings(imgs, ref)
    embeds = tower.encode_images([(i.patches, i.n_vit_h, i.n_vit_w) for i in imgs])
    expected = base.clone()
    covered = torch.zeros(2, 80, dtype=torch.bool)
    for im, e in zip(imgs, embeds, strict=True):
        t = im.types.cuda()
        sl = expected[im.sample_index, im.start : im.start + t.numel()]
        sl[t == ip.IMAGE_START] = tower.image_start
        sl[t == ip.IMAGE_END] = tower.image_end
        sl[t == ip.IMAGE_NEW_LINE] = tower.image_newline
        sl[t == ip.IMAGE] = e
        covered[im.sample_index, im.start : im.start + t.numel()] = True
    assert same(h, expected)
    assert same(h[~covered.cuda()], base[~covered.cuda()])
    assert rel_err(h, ref) < 5e-2
    # delimiters are copied bit for bit
    t0 = imgs[0].types
    assert same(h[0, 3][None], tower.image_start[None]) and t0[0] == ip.IMAGE_START
    assert same(h[0, 3 + t0.numel() - 1][None], tower.image_end[None])


@cuda
def test_merge_fails_closed():
    _, _, tower, _ = _make(1, seed=7)
    h = bf(1, 30, 5120, seed=60)
    snap = h.clone()
    ok = _image_input(0, 0, 3, 3, 61)  # 1 row: 1 + 2 + 1 = 4 slots... span 4 tokens
    bad_slots = _image_input(0, 0, 3, 3, 62)
    bad_slots.types = ip.image_token_types(2, 2)
    far = _image_input(0, 28, 3, 3, 63)
    neg = _image_input(0, -1, 3, 3, 64)
    sample = _image_input(1, 0, 3, 3, 65)
    overlap = _image_input(0, 2, 3, 3, 66)
    wrong_type = _image_input(0, 10, 3, 3, 67)
    wrong_type.types = torch.tensor([0, 1, 4, 3])
    for bad in ([bad_slots], [far], [neg], [sample], [ok, overlap], [wrong_type]):
        with pytest.raises(ValueError):
            tower.merge_image_embeddings(h, bad)
        assert same(h, snap)
    with pytest.raises(ValueError):
        tower.merge_image_embeddings(h[:, :, :100], [ok])
    with pytest.raises(ValueError):
        tower.merge_image_embeddings(h.float(), [ok])
    assert tower.merge_image_embeddings(h, []) is h


# --------------------------------------------------------------------------- image processor
class Args:
    vision_patch_size = 14
    vision_downsample_ratio = 3
    vision_min_pixels = 295936
    vision_max_n_token = 1024
    vision_max_wh_ratio = None
    image_token_id = 7
    vision_enabled = True


SIZES = [
    (640, 480),
    (100, 100),
    (4000, 3000),
    (1, 5000),
    (5000, 1),
    (1920, 1080),
    (30, 700),
    (3, 3),
]


def test_plan_image_grid_restated_values():
    a = Args()
    # 640x480 = 307200 >= min_pixels: 14-px cells -> 46 x 35 patches -> 12 x 16 tokens
    n_llm_h, n_llm_w, best_h, best_w = ip.plan_image_grid(640, 480, a)
    assert (best_h, best_w) == (490, 644) and (n_llm_h, n_llm_w) == (12, 16)
    assert ip.num_image_tokens(12, 16) == 12 * 17 + 2
    for w, h in SIZES:
        nh, nw, bh, bw = ip.plan_image_grid(w, h, a)
        assert ip.num_image_tokens(nh, nw) <= 1024
        assert bh % 14 == 0 and bw % 14 == 0
        assert (nh, nw) == ip.llm_grid(bh, bw, 14, 3)


def test_image_token_types_layout():
    t = ip.image_token_types(2, 3)
    assert t.tolist() == [0, 1, 1, 1, 2, 1, 1, 1, 2, 3]
    assert t.numel() == ip.num_image_tokens(2, 3)


def test_matches_official_functions():
    if not OFFICIAL_IP or not os.path.exists(OFFICIAL_IP):
        pytest.skip("set DSV41_OFFICIAL_IMAGE_PROCESSOR to the official image_processor.py")
    pil = pytest.importorskip("PIL.Image")
    spec = importlib.util.spec_from_file_location("official_image_processor", OFFICIAL_IP)
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)
    a = Args()
    sizes = SIZES + [(w, h) for w in (200, 777, 2048) for h in (50, 513, 1500, 9000)]
    for w, h in sizes:
        assert ip.plan_image_grid(w, h, a) == off.plan_image_grid(w, h, a)
    for h, w in [(1, 1), (3, 4), (32, 32), (7, 100)]:
        assert ip.num_image_tokens(h, w) == off.num_image_tokens(h, w)
        assert torch.equal(ip.image_token_types(h, w), off.image_token_types(h, w))
    for args in (Args(), type("A", (Args,), {"vision_max_wh_ratio": 4.0})()):
        for h, w in [(1, 5000), (60, 4000)]:
            assert ip.plan_image_grid(w, h, args) == off.plan_image_grid(w, h, args)
    # load_image: the same encoded image gives byte-identical patches and grids (the official
    # function takes a record: {"data": raw bytes})
    import io

    g = torch.Generator().manual_seed(0)
    for size, args in (
        ((640, 480), Args()),
        ((97, 301), Args()),
        ((1500, 200), type("A", (Args,), {"vision_max_wh_ratio": 4.0})()),
    ):
        pixels = torch.randint(0, 256, (size[1], size[0], 3), generator=g, dtype=torch.uint8)
        buf = io.BytesIO()
        pil.fromarray(pixels.numpy(), "RGB").save(buf, "PNG")
        ours = ip.load_image(buf.getvalue(), args)
        theirs = off.load_image({"data": buf.getvalue()}, args)
        assert ours[1:] == tuple(theirs[1:])
        assert torch.equal(ours[0].view(torch.int16), theirs[0].view(torch.int16))


def test_build_vl_inputs_layout_and_load_image():
    pil = pytest.importorskip("PIL.Image")
    a = Args()
    img = pil.new("RGB", (640, 480), (10, 200, 30))
    ids = [5, 6, a.image_token_id, 8, a.image_token_id, 9]
    tokens, types, inputs = ip.build_vl_inputs(ids, [img, img], a.image_token_id, a)
    n = ip.num_image_tokens(12, 16)
    assert len(tokens) == len(types) == 4 + 2 * n
    assert tokens[:2] == [5, 6] and types[:2] == [ip.TEXT] * 2
    assert [i.start for i in inputs] == [2, 2 + n + 1]
    assert tokens[2 + n] == 8 and types[2 + n] == ip.TEXT and tokens[-1] == 9
    for im in inputs:
        assert (im.n_vit_h, im.n_vit_w) == (35, 46) and im.sample_index == 0
        assert im.patches.shape == (35 * 46, 3, 14, 14) and im.patches.dtype == torch.bfloat16
        assert types[im.start : im.start + n] == im.types.tolist()
        assert all(tokens[im.start + j] == a.image_token_id for j in range(n))
    assert ip.build_vl_inputs([1, 2], [], a.image_token_id, a) == ([1, 2], [ip.TEXT] * 2, None)
    with pytest.raises(ValueError):
        ip.build_vl_inputs(ids, [img], a.image_token_id, a)
    a2 = Args()
    a2.vision_enabled = False
    with pytest.raises(ValueError):
        ip.build_vl_inputs(ids, [img, img], a.image_token_id, a2)
    # bytes and PIL inputs give the same patches; pixel (0, 0) of the solid image is 10,200,30
    import io

    buf = io.BytesIO()
    img.save(buf, "PNG")
    p_bytes = ip.load_image(buf.getvalue(), a)[0]
    assert torch.equal(p_bytes, inputs[0].patches)

    # 640x480 is scaled to 644x483 and centred on a 644x490 grey (127) canvas: pixel (0, 0) is
    # padding, the centre pixel (x 322, y 245) is the image colour
    def norm(rgb):
        return ((torch.tensor(rgb, dtype=torch.float32) / 255 - 0.5) / 0.5).bfloat16()

    assert torch.equal(p_bytes[0, :, 0, 0], norm([127.0, 127.0, 127.0]))
    centre = (245 // 14) * 46 + 322 // 14
    assert torch.equal(p_bytes[centre, :, 245 % 14, 322 % 14], norm([10.0, 200.0, 30.0]))
    with pytest.raises(TypeError):
        ip.load_image(123, a)
