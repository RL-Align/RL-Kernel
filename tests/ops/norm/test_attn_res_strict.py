# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GPU tests of the strict AttnRes mix (``attn-res-cuda-v1``, RFC #924 item 24).

Accuracy against an FP64 reference (forward and autograd backward), bitwise batch invariance,
parameter-gradient determinism, train (fwd+bwd, full batch) vs rollout (no_grad, decode-sized
slices) equality, misaligned storage, fail-closed validation and the block-of-12 boundary chain.
"""

import pytest
import torch

from rl_engine.contracts.operators.attn_res import (
    AttnResContract,
    attn_res_layer_schedule,
    kimi_k31_attn_res_contract,
)
from rl_engine.ops.norm.attn_res import attn_res_mix, attn_res_mix_reference
from rl_engine.ops.norm.attn_res_chain import attn_res_chain, make_chain_params

pytestmark = [pytest.mark.ws1, pytest.mark.cuda_only]

if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)

EPS = 1e-5
KS = [1, 2, 3, 4, 7, 8]  # 8 = ceil(93 / 12) block starts, the maximum for Kimi-K3.1
DTYPES = [torch.bfloat16, torch.float32]
HS = [7168, 96, 37]  # K3.1 hidden; VEC=8 small; VEC=1 (H % 8 != 0)


def _contract(H):
    return AttnResContract(hidden=H, eps=EPS)


def _make(T, k, H, dtype, seed=0, wdtype=torch.float32):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=gen) * scale

    prefix = rnd(T, H).to(dtype)
    block = rnd(T, k, H).to(dtype)
    nw = (1.0 + rnd(H, scale=0.2)).to(wdtype)
    pw = rnd(H).to(wdtype)
    dout = rnd(T, H).to(dtype)
    return prefix, block, nw, pw, dout


def _run(prefix, block, nw, pw, dout, H, clone=True):
    """Forward + backward; ``clone=False`` keeps the caller's storage and so its alignment."""
    leaves = [t.detach() for t in (prefix, block, nw, pw)]
    leaves = [(t.clone() if clone else t).requires_grad_(True) for t in leaves]
    out = attn_res_mix(*leaves, contract=_contract(H))
    out.backward(dout)
    return out.detach(), [t.grad for t in leaves]


def _ref(prefix, block, nw, pw, dout):
    leaves = [t.detach().double().requires_grad_(True) for t in (prefix, block, nw, pw)]
    out = attn_res_mix_reference(*leaves, EPS)
    out.backward(dout.double())
    return out.detach(), [t.grad for t in leaves]


def _rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-300)).item()


def _ordered(t):
    i = t.view(torch.int16).to(torch.int32)
    m = i & 0x7FFF
    return torch.where(i < 0, -m, m)


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


@pytest.mark.parametrize("H", HS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("k", KS)
def test_forward_vs_fp64(k, dtype, H):
    prefix, block, nw, pw, _ = _make(33, k, H, dtype)
    out = attn_res_mix(prefix, block, nw, pw, contract=_contract(H))
    assert out.dtype == dtype and out.shape == (33, H)
    ref = attn_res_mix_reference(prefix, block, nw, pw, EPS)
    if dtype == torch.float32:
        assert _rel(out, ref) < 2e-6
        return
    # BF16 rounding of the result (rel rms ~1e-3); elements that cancel to ~0 can differ by
    # several ulps from the correctly rounded FP64 value, so compare in L2 plus exact-match rate.
    assert _rel(out, ref) < 2e-3
    same = (_ordered(out) == _ordered(ref.to(torch.bfloat16))).float().mean().item()
    assert same >= 0.99


@pytest.mark.parametrize("H", HS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("k", KS)
def test_backward_vs_fp64(k, dtype, H):
    args = _make(33, k, H, dtype, seed=1)
    out, grads = _run(*args, H)
    _, ref_grads = _ref(*args)
    # BF16 gradients are rounded to BF16 (rel ~ 2**-9); FP32 ones are accurate to ~1e-6.
    tol = 8e-3 if dtype == torch.bfloat16 else 3e-5
    for name, g, r in zip(
        ("d_prefix", "d_block", "d_norm", "d_proj"), grads, ref_grads, strict=True
    ):
        assert g.dtype == (dtype if name in ("d_prefix", "d_block") else torch.float32)
        if name in ("d_prefix", "d_block"):
            limit = tol
        else:  # parameter gradients: sums over tokens of cancelling terms
            limit = 5e-4 if dtype == torch.float32 else 2e-3
        assert _rel(g, r) < limit


def test_backward_bf16_weights_and_k31_shape():
    c = kimi_k31_attn_res_contract(
        {"hidden_size": 7168, "rms_norm_eps": 1e-5, "attn_res_block_size": 12}
    )
    args = _make(40, 8, c.hidden, torch.bfloat16, seed=2, wdtype=torch.bfloat16)
    leaves = [t.detach().clone().requires_grad_(True) for t in args[:4]]
    attn_res_mix(*leaves, contract=c).backward(args[4])
    _, ref_grads = _ref(*args)
    assert leaves[2].grad.dtype == torch.bfloat16 and leaves[3].grad.dtype == torch.bfloat16
    for g, r in zip((t.grad for t in leaves), ref_grads, strict=True):
        assert _rel(g, r) < 1.5e-2


def test_param_grad_skipped_when_weights_frozen():
    prefix, block, nw, pw, dout = _make(8, 3, 96, torch.float32)
    p = prefix.clone().requires_grad_(True)
    b = block.clone().requires_grad_(True)
    attn_res_mix(p, b, nw, pw, contract=_contract(96)).backward(dout)
    _, full = _run(prefix, block, nw, pw, dout, 96)
    assert _same(p.grad, full[0]) and _same(b.grad, full[1])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("H", [7168, 37])
@pytest.mark.parametrize("k", [1, 8])
def test_batch_invariance_forward_and_backward(k, H, dtype):
    T = 19
    args = _make(T, k, H, dtype, seed=3)
    out, grads = _run(*args, H)
    for t in (0, 7, T - 1):
        sl = [a[t : t + 1].contiguous() if i != 2 and i != 3 else a for i, a in enumerate(args)]
        o1, g1 = _run(*sl, H)
        assert _same(o1[0], out[t])
        assert _same(g1[0][0], grads[0][t]) and _same(g1[1][0], grads[1][t])
    # other tokens changing leaves a token's bits untouched
    other = [a.clone() for a in args]
    other[0][:5] = other[0][5:10]
    other[1][:5] = other[1][5:10]
    o2, g2 = _run(*other, H)
    assert _same(o2[10:], out[10:])
    assert _same(g2[0][10:], grads[0][10:]) and _same(g2[1][10:], grads[1][10:])


@pytest.mark.parametrize("dtype", DTYPES)
def test_param_grad_run_to_run_determinism(dtype):
    args = _make(2051, 8, 7168, dtype, seed=4)
    _, ref = _run(*args, 7168)
    for _ in range(4):
        _, again = _run(*args, 7168)
        for a, b in zip(ref, again, strict=True):
            assert _same(a, b)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("k", [1, 8])
def test_train_vs_rollout_bitwise(k, dtype):
    H, T = 7168, 67
    prefix, block, nw, pw, dout = _make(T, k, H, dtype, seed=5)
    train, _ = _run(prefix, block, nw, pw, dout, H)
    pieces, start = [], 0
    with torch.no_grad():
        for n in (1, 1, 3, 8, 1, 16, 5, 32):  # decode-sized slices
            sl = slice(start, start + n)
            pieces.append(attn_res_mix(prefix[sl], block[sl], nw, pw, contract=_contract(H)))
            start += n
    assert start == T
    assert _same(torch.cat(pieces), train)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("H", [7168, 37])
def test_misaligned_storage_gives_same_bits(dtype, H):
    T, k = 11, 4
    args = _make(T, k, H, dtype, seed=6)
    out, grads = _run(*args, H)

    def shifted(t):
        flat = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
        view = flat[1:].view(t.shape)
        view.copy_(t)
        assert view.data_ptr() % 16 != 0
        return view

    sh = [shifted(a) for a in args]
    o2, g2 = _run(*sh, H, clone=False)
    assert _same(o2, out)
    for a, b in zip(grads, g2, strict=True):
        assert _same(a, b)


def test_fail_closed():
    H = 96
    c = _contract(H)
    p, b, nw, pw, _ = _make(4, 3, H, torch.float32)
    attn_res_mix(p, b, nw, pw, contract=c)  # baseline works
    with pytest.raises(ValueError, match="unknown attn_res impl"):
        attn_res_mix(p, b, nw, pw, contract=c, impl="triton")
    with pytest.raises(ValueError):
        attn_res_mix(p, b, nw, pw, contract=AttnResContract(hidden=H + 1, eps=EPS))
    with pytest.raises(ValueError, match="requires CUDA"):
        attn_res_mix(p.cpu(), b.cpu(), nw.cpu(), pw.cpu(), contract=c)
    with pytest.raises(ValueError):  # k = 0: NeMo skips the mix, the op does not accept it
        attn_res_mix(p, b[:, :0], nw, pw, contract=c)
    with pytest.raises(ValueError):
        attn_res_mix(p, p.new_zeros(4, 17, H), nw, pw, contract=c)
    with pytest.raises(ValueError):
        attn_res_mix(p.double(), b.double(), nw, pw, contract=c)
    with pytest.raises(ValueError):
        attn_res_mix(p, b.bfloat16(), nw, pw, contract=c)
    with pytest.raises(ValueError):
        attn_res_mix(p, b, nw.view(1, H), pw, contract=c)
    with pytest.raises(ValueError):
        attn_res_mix(p, b, nw, pw.double(), contract=c)
    with pytest.raises(ValueError, match="contiguous"):
        attn_res_mix(p, b.transpose(0, 1).contiguous().transpose(0, 1), nw, pw, contract=c)
    with pytest.raises(ValueError, match="contiguous"):
        attn_res_mix(torch.cat((p, p), 1)[:, ::2], b, nw, pw, contract=c)
    with pytest.raises(ValueError):
        attn_res_mix(p, b[:2], nw, pw, contract=c)
    with pytest.raises(ValueError, match="contract"):
        attn_res_mix(p, b, nw, pw, contract="attn-res-cuda-v1")
    with pytest.raises(ValueError):
        AttnResContract(hidden=H, eps=EPS, profile="attn-res-triton-v1")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_kernel_rejects_tensors_on_another_device():
    from rl_engine.backends.cuda.norm.attn_res import backend

    H, T, k = 96, 4, 3
    prefix, block, _, _, dout = _make(T, k, H, torch.float32)
    sw, rows = prefix.new_ones(H), prefix.new_empty(T, H)
    stats = prefix.new_empty(3, T, k + 1)
    fwd = [prefix, block, sw, EPS, torch.empty_like(prefix), stats]
    bwd = [prefix, block, sw, dout, stats, torch.empty_like(prefix), torch.empty_like(block), rows]
    backend().attn_res_fwd(*fwd)
    backend().attn_res_bwd(*bwd)
    for fn, args in ((backend().attn_res_fwd, fwd), (backend().attn_res_bwd, bwd)):
        for i in range(1, len(args)):
            if isinstance(args[i], torch.Tensor):
                moved = [*args[:i], args[i].to("cuda:1"), *args[i + 1 :]]
                with pytest.raises(RuntimeError, match="must be on cuda:0"):
                    fn(*moved)


def test_empty_batch():
    p, b, nw, pw, _ = _make(0, 2, 96, torch.float32)
    p.requires_grad_(True)
    nw.requires_grad_(True)
    out = attn_res_mix(p, b, nw, pw, contract=_contract(96))
    assert out.shape == (0, 96)
    out.sum().backward()
    assert nw.grad.shape == (96,) and not nw.grad.any()


# ------------------------------------------------------------------- block-of-12 boundary chain


def _chain(dtype, L, H, T, seed=0):
    params = make_chain_params(L, H, dtype=torch.float32, seed=seed)
    gen = torch.Generator(device="cuda").manual_seed(seed + 100)
    x = torch.randn(T, H, device="cuda", generator=gen)
    dout = torch.randn(T, H, device="cuda", generator=gen)
    contract = _contract(H)
    p = params.to(dtype)
    xs = x.detach().to(dtype).clone().requires_grad_(True)
    out, trace = attn_res_chain(
        xs, p, lambda a, b, n, w: attn_res_mix(a, b, n, w, contract=contract)
    )
    out.backward(dout.to(dtype))
    pr = params.to(torch.float64)
    x64 = x.detach().double().requires_grad_(True)
    ref, _ = attn_res_chain(x64, pr, lambda a, b, n, w: attn_res_mix_reference(a, b, n, w, EPS))
    ref.backward(dout.double())
    return (out, xs, p, trace), (ref, x64, pr)


@pytest.mark.parametrize("L", [13, 14, 25])
def test_boundary_chain_fp32_forward_backward_vs_fp64(L):
    (out, xs, p, trace), (ref, x64, pr) = _chain(torch.float32, L, 256, 24, seed=L)
    sched = attn_res_layer_schedule(L, 12)
    assert [t["attn_entries"] for t in trace[:-1]] == [s.entries_in for s in sched]
    assert [t["mlp_entries"] for t in trace[:-1]] == [s.mlp_mix_entries for s in sched]
    assert [t["pushed"] for t in trace[:-1]] == [s.pushes_block for s in sched]
    assert trace[-1]["mlp_entries"] == sched[-1].entries_out
    assert sched[12].entries_in == 1 and sched[12].entries_out == 2  # the crossed boundary
    assert _rel(out, ref) < 1e-4
    assert _rel(xs.grad, x64.grad) < 1e-3
    for a, b in zip(p.leaves(), pr.leaves(), strict=True):
        if b.grad is None:  # layer-0 attention-side mix never runs
            assert a.grad is None
        else:
            assert _rel(a.grad, b.grad) < 1e-3


def test_boundary_chain_bf16_vs_fp64_loose_and_finite():
    # No FP64 bound on the gradients: BF16 rounding through 14 layers makes their error depend on
    # the seed (0.2 to >1 relative). The bitwise rerun below covers the BF16 chain backward and
    # test_backward_vs_fp64 the accuracy of one BF16 mix.
    (out, xs, p, trace), (ref, x64, pr) = _chain(torch.bfloat16, 14, 256, 24, seed=7)
    assert out.dtype == torch.bfloat16
    assert _rel(out, ref) < 1.5e-1
    assert torch.isfinite(xs.grad).all()
    assert all(torch.isfinite(w.grad).all() for w in p.leaves() if w.grad is not None)


@pytest.mark.parametrize("dtype", DTYPES)
def test_boundary_chain_is_run_to_run_bitwise(dtype):
    L, H, T = 14, 256, 24
    a = _chain(dtype, L, H, T, seed=9)[0]
    b = _chain(dtype, L, H, T, seed=9)[0]
    assert _same(a[0], b[0]) and _same(a[1].grad, b[1].grad)
    for wa, wb in zip(a[2].leaves(), b[2].leaves(), strict=True):
        assert (wa.grad is None) == (wb.grad is None)
        if wa.grad is not None:
            assert _same(wa.grad, wb.grad)


def test_param_grad_rows_reaggregate_bitwise_across_batchings():
    from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32
    from rl_engine.ops.norm.attn_res import attn_res_mix_param_grad_rows

    H, T = 7168, 40
    c = _contract(H)
    prefix, block, nw, pw, dout = _make(T, 4, H, torch.bfloat16, seed=8)
    dp, db, rows = attn_res_mix_param_grad_rows(prefix, block, nw, pw, dout, contract=c)
    # matches the autograd path: d_norm = reduce_rows(rows) * proj_weight
    _, grads = _run(prefix, block, nw, pw, dout, H)
    dsw = reduce_rows_fp32(rows)
    assert _same(dp, grads[0]) and _same(db, grads[1])
    assert _same(dsw * pw.float(), grads[2]) and _same(dsw * nw.float(), grads[3])
    # the same tokens batched differently give the same rows, hence the same aggregate
    parts = []
    for sl in (slice(0, 1), slice(1, 8), slice(8, 9), slice(9, 40)):
        parts.append(
            attn_res_mix_param_grad_rows(
                prefix[sl], block[sl], nw, pw, dout[sl].contiguous(), contract=c
            )[2]
        )
    micro = torch.cat(parts)
    assert _same(micro, rows)
    assert _same(reduce_rows_fp32(micro), dsw)
    with pytest.raises(ValueError):
        attn_res_mix_param_grad_rows(prefix, block, nw, pw, dout.float(), contract=c)


@pytest.mark.parametrize("T", [1, 31, 32, 33, 100, 2051])
@pytest.mark.parametrize("H", [96, 7168, 37])
def test_reduce_rows_kernel_is_bitwise_reduce_rows_fp32(T, H):
    from rl_engine.backends.cuda.norm.attn_res import backend
    from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

    rows = torch.randn(T, H, device="cuda") * torch.rand(T, 1, device="cuda").exp()
    assert _same(backend().attn_res_reduce_rows(rows), reduce_rows_fp32(rows))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("k", [1, 8, 9, 16])
@pytest.mark.parametrize("H", [7168, 8192, 9216, 2048])
def test_fast_and_generic_variants_agree_bitwise(k, H, dtype):
    """Aligned inputs take the register-staged kernels where eligible, shifted ones the generic
    kernels; both implement one arithmetic order, so the bits must match."""
    args = _make(5, k, H, dtype, seed=11)
    out, grads = _run(*args, H)

    def shifted(t):
        flat = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
        view = flat[1:].view(t.shape)
        view.copy_(t)
        return view

    # _run clones its inputs, restoring alignment and defeating this control.
    leaves = [shifted(a).requires_grad_(True) for a in args[:-1]]
    assert leaves[0].data_ptr() % 16 != 0
    o2 = attn_res_mix(*leaves, contract=_contract(H))
    o2.backward(shifted(args[-1]))
    g2 = [a.grad for a in leaves]
    assert _same(o2, out)
    for a, b in zip(grads, g2, strict=True):
        assert _same(a, b)
