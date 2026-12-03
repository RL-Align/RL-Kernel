# SPDX-License-Identifier: Apache-2.0
"""Validates the CUDA development path of the ROCm DeepSeek-V4.1 Triton ops only.

The ops under rl_engine/backends/rocm are production code for ROCm. They also run on NVIDIA GPUs
so the model can be developed and tested there; these tests check that path against PyTorch
references with tolerances. They do not validate ROCm numerics (see the existing ROCm tests).
"""

from pathlib import Path

import pytest
import torch

from rl_engine.backends.rocm.dev_platform import IS_ROCM, launch_kwargs

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or IS_ROCM,
    reason="CUDA development path test: needs an NVIDIA GPU",
)

DEV = "cuda"


def _bits(a, b):
    return a.shape == b.shape and a.contiguous().view(torch.uint8).equal(
        b.contiguous().view(torch.uint8)
    )


def _run(fn, inputs, grad):
    xs = [x.detach().clone().requires_grad_(True) for x in inputs]
    y = fn(*xs)
    gs = torch.autograd.grad(y, xs, grad)
    return y.detach(), tuple(g.detach() for g in gs)


def _check(fn, ref, inputs, grad, rtol, atol):
    y, gs = _run(fn, inputs, grad)
    ref_y, ref_gs = _run(ref, inputs, grad)
    torch.testing.assert_close(y, ref_y, rtol=rtol, atol=atol)
    for g, w in zip(gs, ref_gs, strict=True):
        assert torch.isfinite(g).all()
        torch.testing.assert_close(g, w, rtol=rtol, atol=atol)
    y2, gs2 = _run(fn, inputs, grad)
    for a, b in zip((y, *gs), (y2, *gs2), strict=True):
        assert _bits(a, b)


def test_launch_kwargs_helper_on_cuda():
    cfg = {"num_warps": 4, "waves_per_eu": 2, "matrix_instr_nonkdim": 16, "kpack": 1}
    assert launch_kwargs(cfg) == {"num_warps": 4}


# --- compressor pool, engram gate, rmsnorm -------------------------------------------------


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("d", [17, 512])
def test_compressor_pool(ratio, d):
    from rl_engine.backends.rocm.attention.v41_compressor_pool import compressor_pool
    from rl_engine.models.deepseek_v41.reference import compressor_pool_reference

    torch.manual_seed(11)
    inputs = [torch.randn(2, 3, ratio, d, device=DEV) for _ in range(2)]
    _check(
        compressor_pool,
        compressor_pool_reference,
        inputs,
        torch.randn(2, 3, d, device=DEV),
        1e-4,
        2e-6,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_engram_gated_residual(dtype):
    from rl_engine.backends.rocm.engram.gated_residual import engram_gated_residual
    from rl_engine.models.deepseek_v41.reference import engram_gated_residual_reference

    torch.manual_seed(91)
    d = 128
    inputs = [torch.randn(2, 3, 4, d, device=DEV, dtype=dtype) for _ in range(2)]
    inputs += [torch.randn(2, 3, d, device=DEV, dtype=dtype)]
    inputs += [torch.randn(4, d, device=DEV) for _ in range(2)]
    mask = torch.tensor([[True, False, True], [False, True, True]], device=DEV)
    tol = (1e-3, 3e-5) if dtype == torch.float32 else (3e-2, 3e-2)
    _check(
        lambda *xs: engram_gated_residual(*xs, mask),
        lambda *xs: engram_gated_residual_reference(*xs, mask),
        inputs,
        torch.randn_like(inputs[0]),
        *tol,
    )


@pytest.mark.parametrize("d", [17, 1280])
def test_rmsnorm(d):
    from rl_engine.backends.rocm.norm.v41_rmsnorm import rmsnorm

    torch.manual_seed(12)
    eps = 1e-6
    x, w = torch.randn(2, 3, d, device=DEV), torch.randn(d, device=DEV)

    def ref(x, w):
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)) * w

    _check(lambda x, w: rmsnorm(x, w, eps=eps), ref, [x, w], torch.randn_like(x), 3e-4, 3e-5)


# --- FP8 / FP4 codecs, RoPE ----------------------------------------------------------------


def test_fp8_quantizer_and_linear():
    from rl_engine.backends.rocm.gemm.v41_fp8 import V41FP8Linear, quantize_fp8_block32

    torch.manual_seed(18)
    n, k = 64, 96
    x = torch.randn(3, k, device=DEV, dtype=torch.bfloat16)
    blocks = x.float().reshape(3, -1, 32)
    scale = 2.0 ** torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-4) / 448))
    codes = (blocks / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    q = quantize_fp8_block32(x)
    assert q.codes.equal(codes.reshape(x.shape).view(torch.uint8))
    assert q.scales.equal(scale.to(torch.float8_e8m0fnu).view(torch.uint8))

    w = (torch.randn(n, k, device=DEV) * 0.1).to(torch.float8_e4m3fn)
    ws = (2.0 ** torch.randint(-2, 2, (n // 32, k // 32), device=DEV).float()).to(
        torch.float8_e8m0fnu
    )
    mod = V41FP8Linear(w, ws)
    xg = x.clone().requires_grad_(True)
    dy = torch.randn(3, n, device=DEV, dtype=torch.bfloat16)
    y = mod(xg)
    dx = torch.autograd.grad(y, xg, dy)[0]
    a = q.codes.view(torch.float8_e4m3fn).float().reshape(3, -1, 32)
    a = (a * q.scales.view(torch.float8_e8m0fnu).float().unsqueeze(-1)).reshape(3, k)
    weight = w.float() * ws.float().repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)
    torch.testing.assert_close(y, (a @ weight.t()).bfloat16(), rtol=1.5e-2, atol=0.02)
    torch.testing.assert_close(dx, (dy.float() @ weight).bfloat16(), rtol=2e-2, atol=0.05)
    xg2 = x.clone().requires_grad_(True)
    assert _bits(y, mod(xg2))
    xg3 = x.clone().requires_grad_(True)
    assert _bits(dx, torch.autograd.grad(mod(xg3), xg3, dy)[0])


@pytest.mark.parametrize("group,e4scale", [(32, False), (16, True)])
def test_fp4_roundtrip(group, e4scale):
    from rl_engine.backends.rocm.attention.v41_transforms import fp4_roundtrip

    torch.manual_seed(44)
    x = torch.randn(2, 3, 512, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    y = fp4_roundtrip(x, group=group, e4m3_scale=e4scale)
    blocks = x.detach().float().reshape(-1, group)
    if e4scale:
        scale = (blocks.abs().amax(-1).clamp_min(6 * 2**-9) / 6).to(torch.float8_e4m3fn).float()
    else:
        scale = 2.0 ** torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(6 * 2**-126) / 6))
    normalized = (blocks / scale[:, None]).clamp(-6, 6)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=DEV)
    distance = (normalized.abs()[..., None] - levels).abs()
    choices = distance == distance.amin(-1, keepdim=True)
    favored = choices & (torch.arange(8, device=DEV) % 2 == 0)
    selected = torch.where(favored.any(-1, keepdim=True), favored, choices).int().argmax(-1)
    ref = (torch.copysign(levels[selected], normalized) * scale[:, None]).reshape(x.shape)
    off = (y.float() - ref).abs() > 1e-2
    if e4scale:
        # The non-power-of-two scale divides with CUDA's approximate division, so a value
        # sitting on a rounding tie can land on the neighbouring level (one step at most).
        assert off.float().mean() <= 0.01
        step = 2 * scale.reshape(*x.shape[:-1], -1, 1).expand(*x.shape[:-1], -1, group)
        assert (y.float() - ref).abs()[off].le(step.reshape(x.shape)[off] * 1.01).all()
    else:
        assert not off.any()
    dy = torch.randn_like(x)
    assert torch.autograd.grad(y, x, dy)[0].equal(dy)
    assert _bits(y, fp4_roundtrip(x, group=group, e4m3_scale=e4scale))


def test_fp8_roundtrip():
    from rl_engine.backends.rocm.attention.v41_transforms import fp8_roundtrip
    from rl_engine.models.deepseek_v41.reference import quant_dequant_reference

    x = torch.randn(2, 3, 512, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    y = fp8_roundtrip(x)
    torch.testing.assert_close(y, quant_dequant_reference(x.detach()), rtol=0, atol=1e-2)
    dy = torch.randn_like(x)
    assert torch.autograd.grad(y, x, dy)[0].equal(dy)
    assert _bits(y, fp8_roundtrip(x))


@pytest.mark.parametrize("inverse", [False, True])
def test_rotary(inverse):
    from rl_engine.backends.rocm.attention.v41_transforms import rotary

    torch.manual_seed(5)
    x = torch.randn(2, 3, 4, 512, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    angle = torch.randn(2, 3, 32, device=DEV)
    cos, sin = angle.cos(), angle.sin()
    y = rotary(x, cos, sin, inverse=inverse)
    tail = torch.view_as_complex(x.float()[..., -64:].reshape(2, 3, 4, 32, 2))
    freq = torch.complex(cos, -sin if inverse else sin).unsqueeze(-2)
    ref = torch.cat((x[..., :448], torch.view_as_real(tail * freq).flatten(-2).bfloat16()), -1)
    torch.testing.assert_close(y, ref, rtol=0.01, atol=0.01)
    dy = torch.randn_like(y)
    dx = torch.autograd.grad(y, x, dy, retain_graph=True)[0]
    torch.testing.assert_close(dx, torch.autograd.grad(ref, x, dy)[0], rtol=0.01, atol=0.01)
    assert _bits(y, rotary(x, cos, sin, inverse=inverse))


# --- engram hash and resident rows ---------------------------------------------------------


def test_engram_hash_matches_scalar_reference():
    from rl_engine.backends.rocm.engram.ngram_hash import EngramHash
    from rl_engine.models.deepseek_v41.config import DeepSeekV41Config

    path = Path(__file__).parents[2] / "models/deepseek_v41/fixtures/config.json"
    c = DeepSeekV41Config.from_json(path)
    vocab, compressed_vocab = c.text["vocab_size"], c.text["engram_compressed_vocab_size"]
    token_map = torch.arange(vocab, device=DEV) % compressed_vocab
    mod = EngramHash(c, token_map, max_batch_size=2, max_seq_len=16)
    ids = torch.tensor([[0, 1, 2, 3, 4, 5], [10, 129279, 4, 8, 14, 20]], device=DEV)
    mask = torch.tensor([[1, 1, 0, 1, 1, 1], [1, 0, 1, 1, 1, 1]], device=DEV, dtype=torch.bool)
    full = mod(ids, token_mask=mask)
    compressed, alive = token_map[ids].cpu().tolist(), mask.cpu().tolist()
    mult = mod.multipliers.cpu().tolist()
    primes = mod.primes.cpu().tolist()
    offs = mod.offsets.cpu().tolist()
    want = torch.empty_like(full, device="cpu")
    for b in range(2):
        for s in range(6):
            for layer in range(2):
                rolling, blocked = 0, False
                for shift in range(4):
                    p = s - shift
                    blocked = blocked or p < 0 or not alive[b][max(p, 0)]
                    token = mod.pad if blocked else compressed[b][p]
                    rolling ^= token * mult[layer][shift]
                    if shift:
                        for h in range(8):
                            col = (shift - 1) * 8 + h
                            want[b, s, layer, col] = rolling % primes[layer][col] + offs[layer][col]
    assert torch.equal(full.cpu(), want)
    assert torch.equal(full, mod(ids, token_mask=mask))


def test_resident_engram_rows():
    from rl_engine.backends.rocm.engram.embedding import ResidentEngramRows

    torch.manual_seed(3)
    rows, d = 8, 64
    w = (torch.randn(rows, d, device=DEV) * 0.2).to(torch.float8_e4m3fn)
    s = (2.0 ** torch.randint(-3, 3, (rows, d // 32), device=DEV).float()).to(torch.float8_e8m0fnu)
    ids = torch.arange(rows, device=DEV, dtype=torch.int64) * 3
    mod = ResidentEngramRows(ids, w, s)
    query = torch.tensor([[0, 9, 21], [3, 3, 6]], device=DEV)
    y = mod(query)
    pos = query // 3
    ref = w.float()[pos] * s.float().repeat_interleave(32, 1)[pos]
    assert torch.equal(y.float(), ref.bfloat16().float())
    assert _bits(y, mod(query))


# --- delayed mHC primitives ----------------------------------------------------------------


def _sinkhorn_reference(m, s, b, iters):
    pre = torch.sigmoid(m[..., :4] * s[0] + b[:4]) + 1e-6
    post = 2 * torch.sigmoid(m[..., 4:8] * s[1] + b[4:8])
    z = (m[..., 8:] * s[2] + b[8:]).reshape(*m.shape[:-1], 4, 4).softmax(-1) + 1e-6
    z = z / (z.sum(-2, keepdim=True) + 1e-6)
    for _ in range(iters - 1):
        z = z / (z.sum(-1, keepdim=True) + 1e-6)
        z = z / (z.sum(-2, keepdim=True) + 1e-6)
    return pre, post, z


@pytest.mark.parametrize("iters", [1, 20])
def test_delayed_split_sinkhorn(iters):
    from rl_engine.backends.rocm.mhc.v41_delayed import split_sinkhorn

    torch.manual_seed(40)
    ops = [
        torch.randn(2, 3, 24, device=DEV) * 0.2,
        torch.randn(3, device=DEV) * 0.3,
        torch.randn(24, device=DEV) * 0.3,
    ]

    def run(kernel):
        xs = [t.clone().requires_grad_() for t in ops]
        ys = kernel(*xs)
        cots = [torch.linspace(-1, 1, y.numel(), device=DEV).reshape(y.shape) for y in ys]
        return (*ys, *torch.autograd.grad(ys, xs, cots))

    actual = run(lambda *xs: split_sinkhorn(*xs, iters=iters))
    for a, b in zip(actual, run(lambda *xs: _sinkhorn_reference(*xs, iters)), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=2e-6)
    for a, b in zip(actual, run(lambda *xs: split_sinkhorn(*xs, iters=iters)), strict=True):
        assert _bits(a, b)


def test_delayed_collapse_and_inverse_rms():
    from rl_engine.backends.rocm.mhc.v41_delayed import collapse, inverse_rms

    torch.manual_seed(51)
    x = torch.randn(2, 3, 4, 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    pre = torch.rand(2, 3, 4, device=DEV, requires_grad=True)
    y = collapse(x, pre)
    dy = torch.randn_like(y)
    gs = torch.autograd.grad(y, (x, pre), dy)
    ref = (x.float() * pre[..., None]).sum(-2).bfloat16()
    torch.testing.assert_close(y, ref, rtol=0.01, atol=0.01)
    for a, b in zip(gs, torch.autograd.grad(ref, (x, pre), dy), strict=True):
        torch.testing.assert_close(a, b, rtol=0.01, atol=0.001)
    assert _bits(y, collapse(x, pre))

    z = torch.randn(3, 2048, device=DEV, requires_grad=True)
    r = inverse_rms(z, eps=1e-20)
    rr = torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-20)
    torch.testing.assert_close(r, rr, rtol=1e-6, atol=1e-7)
    ones = torch.ones_like(r)
    actual = torch.autograd.grad(r, z, ones)[0]
    expected = torch.autograd.grad(rr, z, ones)[0]
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-8)


# --- Triton mHC (pre / post / head) against the PyTorch reference on CPU -------------------

_N, _C, _M = 4, 256, 5


def _mhc_inputs(seed):
    g = torch.Generator().manual_seed(seed)

    def rn(*shape):
        return torch.randn(*shape, generator=g)

    return {
        "residual": rn(_M, _N, _C).bfloat16(),
        "fn": rn(24, _N * _C) * 0.02,
        "scale": torch.tensor([0.5, 0.7, 0.9]),
        "base": rn(24) * 0.1,
        "head_fn": rn(_N, _N * _C) * 0.02,
        "head_scale": torch.tensor([0.5]),
        "head_base": rn(_N) * 0.1,
        "y": rn(_M, _C).bfloat16(),
        "post": 2 * torch.sigmoid(rn(_M, _N)),
        "comb": torch.softmax(rn(_M, _N, _N), -1),
    }


def _fb(fn, tensors, grads, diff_idx):
    leaves = [t.detach().clone().requires_grad_(i in diff_idx) for i, t in enumerate(tensors)]
    outs = fn(*leaves)
    outs = outs if isinstance(outs, tuple) else (outs,)
    diff = [t for t in leaves if t.requires_grad]
    gs = torch.autograd.grad(outs, diff, [g.to(o.dtype) for g, o in zip(grads, outs, strict=True)])
    return [o.detach().float().cpu() for o in outs], [g.detach().float().cpu() for g in gs]


def _compare(dev_fn, ref_fn, tensors, diff_idx):
    cpu = [t.cpu() for t in tensors]
    probe = ref_fn(*cpu)
    probe = probe if isinstance(probe, tuple) else (probe,)
    gen = torch.Generator().manual_seed(7)
    grads = [torch.randn(o.shape, generator=gen) for o in probe]
    dev = [t.to(DEV) for t in tensors]
    outs, gs = _fb(dev_fn, dev, [g.to(DEV) for g in grads], diff_idx)
    ref_outs, ref_gs = _fb(ref_fn, cpu, grads, diff_idx)
    outs2, gs2 = _fb(dev_fn, dev, [g.to(DEV) for g in grads], diff_idx)
    for a, b in zip(outs + gs, ref_outs + ref_gs, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, rtol=3e-2, atol=3e-2)
    for a, b in zip(outs + gs, outs2 + gs2, strict=True):
        assert _bits(a, b)


def test_mhc_post():
    from rl_engine.backends.rocm.mhc.triton_mhc import mhc_post_dsv4
    from rl_engine.ops.mhc import training

    d = _mhc_inputs(1)
    _compare(
        mhc_post_dsv4,
        lambda y, r, p, c: training.mhc_post(y, r, p, c, backend="reference"),
        [d["y"], d["residual"], d["post"], d["comb"]],
        (0, 1, 2, 3),
    )


def test_mhc_pre():
    from rl_engine.backends.rocm.mhc.triton_mhc import mhc_pre_dsv4
    from rl_engine.ops.mhc import training

    d = _mhc_inputs(2)

    def dev(r, fn, s, b):
        post, comb, h = mhc_pre_dsv4(r, fn, s, b)
        return post.reshape(post.shape[0], -1), comb, h

    _compare(
        dev,
        lambda r, fn, s, b: training.mhc_pre(r, fn, s, b, backend="reference"),
        [d["residual"], d["fn"], d["scale"], d["base"]],
        (0,),  # parameter gradients need a canonical backward session
    )


def test_mhc_head():
    from rl_engine.backends.rocm.mhc.triton_mhc import mhc_head_dsv4
    from rl_engine.ops.mhc import training

    d = _mhc_inputs(3)
    _compare(
        mhc_head_dsv4,
        lambda r, fn, s, b: training.mhc_head(r, fn, s, b, backend="reference"),
        [d["residual"], d["head_fn"], d["head_scale"], d["head_base"]],
        (0,),
    )
