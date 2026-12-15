# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GPU acceptance for the strict Kimi-K3.1 KDA short convolution (RFC #924 item 27).

Every bitwise claim is checked with ``torch.equal`` against the torch golden of
``rl_engine.reference.linear_attn.k31_short_conv`` (identical fixed FP32 order).
"""

import os

import pytest
import torch

pytestmark = [pytest.mark.ws1, pytest.mark.cuda_only]

if not torch.cuda.is_available() or torch.version.hip is not None:
    pytest.skip("the K3.1 short-conv kernel needs a CUDA device", allow_module_level=True)

from rl_engine.ops.linear_attn.k31_short_conv import (  # noqa: E402
    conv_weight_from_checkpoint,
    kda_short_conv,
    kda_short_conv_decode_,
    kda_short_conv_fused,
)
from rl_engine.reference.linear_attn.k31_short_conv import (  # noqa: E402
    BWD_TILE,
    short_conv_bwd_reference,
    short_conv_decode_reference,
    short_conv_reference,
    tree_sum_tiles,
)

DEV = "cuda"
BF = torch.bfloat16
LAYER0 = os.environ.get(
    "K31_LAYER0_SAFETENSORS", "/root/autodl-tmp/work/k31_text4l/layer0.safetensors"
)


def _cu(lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)


def _data(lengths, C=256, K=4, wdt=BF, seed=0, state=False, scale=2.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    T, N = sum(lengths), len(lengths)
    x = (torch.randn(T, C, generator=g, device=DEV) * scale).to(BF)
    w = (torch.randn(C, K, generator=g, device=DEV) * 0.5).to(wdt)
    st = (torch.randn(N, C, K - 1, generator=g, device=DEV) * scale).to(BF) if state else None
    dy = torch.randn(T, C, generator=g, device=DEV).to(BF)
    return x, w, _cu(lengths), st, dy


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


LENGTHS = [
    [1],
    [3],
    [64],
    [65],
    [5, 1, 130, 2],
    [200, 0, 1, 63, 64, 65],
    [300, 700, 256, 1, 513],
]


@pytest.mark.parametrize("lengths", LENGTHS, ids=lambda v: "-".join(map(str, v)))
@pytest.mark.parametrize("state", [False, True])
@pytest.mark.parametrize("wdt", [BF, torch.float32])
def test_forward_bytes_equal_golden(lengths, state, wdt):
    x, w, cu, st, _ = _data(lengths, wdt=wdt, state=state)
    y, fin = kda_short_conv(x, w, cu, st)
    ry, rf = short_conv_reference(x, w, cu, st)
    assert _same(y, ry) and _same(fin, rf)


@pytest.mark.parametrize("K", [2, 3, 5, 7, 8])
def test_generic_kernel_sizes(K):
    x, w, cu, st, dy = _data([70, 9, 300], K=K, state=True)
    y, fin = kda_short_conv(x, w, cu, st)
    ry, rf = short_conv_reference(x, w, cu, st)
    assert _same(y, ry) and _same(fin, rf)
    xg = x.clone().requires_grad_()
    wg = w.clone().requires_grad_()
    kda_short_conv(xg, wg, cu, st)[0].backward(dy)
    rdx, rdw = short_conv_bwd_reference(x, w, cu, dy, st)
    assert _same(xg.grad, rdx) and _same(wg.grad, rdw)


@pytest.mark.parametrize("lengths", LENGTHS, ids=lambda v: "-".join(map(str, v)))
@pytest.mark.parametrize("state", [False, True])
@pytest.mark.parametrize("wdt", [BF, torch.float32])
def test_backward_bytes_equal_golden(lengths, state, wdt):
    x, w, cu, st, dy = _data(lengths, wdt=wdt, state=state, seed=1)
    xg = x.clone().requires_grad_()
    wg = w.clone().requires_grad_()
    y, _ = kda_short_conv(xg, wg, cu, st)
    y.backward(dy)
    rdx, rdw = short_conv_bwd_reference(x, w, cu, dy, st)
    assert _same(xg.grad, rdx), "dX differs from the golden"
    assert _same(wg.grad, rdw), "dW differs from the golden"


def test_backward_only_weight_or_only_input():
    x, w, cu, st, dy = _data([300, 20], state=True, seed=2)
    rdx, rdw = short_conv_bwd_reference(x, w, cu, dy, st)
    wg = w.clone().requires_grad_()
    kda_short_conv(x, wg, cu, st)[0].backward(dy)
    assert _same(wg.grad, rdw)
    xg = x.clone().requires_grad_()
    kda_short_conv(xg, w, cu, st)[0].backward(dy)
    assert _same(xg.grad, rdx)


def test_dw_tile_tree_is_the_documented_order():
    parts = torch.randn(7, 5, 3, device=DEV)
    ref = ((parts[0] + parts[1]) + (parts[2] + parts[3])) + ((parts[4] + parts[5]) + parts[6])
    assert torch.equal(tree_sum_tiles(parts), ref)
    assert BWD_TILE == 256


@pytest.mark.parametrize("K", [4, 3])
@pytest.mark.parametrize("wdt", [BF, torch.float32])
def test_decode_bytes_equal_golden_and_inplace(K, wdt):
    N, S, C = 6, 11, 256
    g = torch.Generator(device=DEV).manual_seed(3)
    x = (torch.randn(N, C, generator=g, device=DEV) * 2).to(BF)
    w = (torch.randn(C, K, generator=g, device=DEV) * 0.5).to(wdt)
    pool = (torch.randn(S, C, K - 1, generator=g, device=DEV) * 2).to(BF)
    slots = torch.tensor([9, 0, 4, 7, 2, 10], dtype=torch.int64, device=DEV)
    ref_pool = pool.clone()
    ry = short_conv_decode_reference(x, w, ref_pool, slots)
    y = kda_short_conv_decode_(x, w, pool, slots)
    assert _same(y, ry) and _same(pool, ref_pool)
    untouched = [i for i in range(S) if i not in slots.tolist()]
    assert untouched  # slots 1, 3, 5, 6, 8 keep their state


def test_chunked_prefill_and_decode_equal_one_shot():
    """Any split into prefill chunks plus single-token decode == one-shot prefill, bitwise."""
    C, K, T = 256, 4, 333
    x, w, _, _, _ = _data([T], C=C, K=K, seed=5)
    cu1 = _cu([T])
    y_ref, fin_ref = kda_short_conv(x, w, cu1)
    for chunk in (1, 2, 3, 7, 64, 100, T):
        st, outs, pos = None, [], 0
        while pos < T:
            n = min(chunk, T - pos)
            yc, st = kda_short_conv(x[pos : pos + n].contiguous(), w, _cu([n]), st)
            outs.append(yc)
            pos += n
        assert _same(torch.cat(outs), y_ref), f"chunk={chunk}"
        assert _same(st, fin_ref), f"chunk={chunk} final state"
    for split in (0, 1, 2, 3, 50, T - 1):
        if split:
            yp, st = kda_short_conv(x[:split].contiguous(), w, _cu([split]))
            pool = st.clone()
            outs = [yp]
        else:
            pool = torch.zeros(1, C, K - 1, dtype=BF, device=DEV)
            outs = []
        slots = torch.zeros(1, dtype=torch.int64, device=DEV)
        for t in range(split, T):
            outs.append(kda_short_conv_decode_(x[t : t + 1].contiguous(), w, pool, slots))
        assert _same(torch.cat(outs), y_ref), f"decode from {split}"
        assert _same(pool, fin_ref), f"decode final state from {split}"


def test_decode_batch_of_sequences_matches_prefill_continuation():
    C, K, N = 256, 4, 5
    x, w, cu, _, _ = _data([9, 4, 17, 1, 30], C=C, K=K, seed=6)
    _, fin = kda_short_conv(x, w, cu)
    g = torch.Generator(device=DEV).manual_seed(7)
    nxt = (torch.randn(N, C, generator=g, device=DEV) * 2).to(BF)
    pool = fin.clone()
    slots = torch.arange(N, dtype=torch.int64, device=DEV)
    yd = kda_short_conv_decode_(nxt, w, pool, slots)
    # one-shot prefill of (prefix + next token) per sequence
    for s in range(N):
        a, b = int(cu[s]), int(cu[s + 1])
        xs = torch.cat([x[a:b], nxt[s : s + 1]]).contiguous()
        ys, fs = kda_short_conv(xs, w, _cu([b - a + 1]))
        assert _same(yd[s : s + 1], ys[-1:]) and _same(pool[s : s + 1], fs)


def test_batch_invariance_forward_and_backward():
    lengths = [37, 300, 5, 129]
    x, w, cu, st, dy = _data(lengths, state=True, seed=8)
    y, fin = kda_short_conv(x, w, cu, st)
    xg = x.clone().requires_grad_()
    kda_short_conv(xg, w, cu, st)[0].backward(dy)
    for s, n in enumerate(lengths):
        a, b = int(cu[s]), int(cu[s + 1])
        xa = x[a:b].contiguous()
        ya, fa = kda_short_conv(xa, w, _cu([n]), st[s : s + 1].contiguous())
        assert _same(ya, y[a:b]) and _same(fa, fin[s : s + 1])
        xs = xa.clone().requires_grad_()
        kda_short_conv(xs, w, _cu([n]), st[s : s + 1].contiguous())[0].backward(
            dy[a:b].contiguous()
        )
        assert _same(xs.grad, xg.grad[a:b]), f"dX of sequence {s} depends on the pack"


def test_no_gradient_leak_across_sequences():
    lengths = [40, 90, 10]
    x, w, cu, st, dy = _data(lengths, state=True, seed=9)
    xg = x.clone().requires_grad_()
    kda_short_conv(xg, w, cu, st)[0].backward(dy)
    base = xg.grad.clone()
    dy2 = dy.clone()
    dy2[40:130] = 0
    x2 = x.clone().requires_grad_()
    kda_short_conv(x2, w, cu, st)[0].backward(dy2)
    assert _same(x2.grad[:40], base[:40]) and _same(x2.grad[130:], base[130:])
    assert not x2.grad[40:130].any()
    # the first tokens of a sequence do not read the previous sequence's last tokens
    xz = x.clone()
    xz[:40] = 0
    assert _same(kda_short_conv(xz, w, cu, st)[0][40:], kda_short_conv(x, w, cu, st)[0][40:])


def test_run_to_run_bytes():
    x, w, cu, st, dy = _data([300, 700, 41], state=True, seed=10)
    outs = []
    for _ in range(3):
        xg = x.clone().requires_grad_()
        wg = w.clone().requires_grad_()
        y, fin = kda_short_conv(xg, wg, cu, st)
        y.backward(dy)
        outs.append((y, fin, xg.grad, wg.grad))
    for o in outs[1:]:
        assert all(_same(a, b) for a, b in zip(outs[0], o, strict=True))


def test_fused_equals_three_separate_calls():
    cq, ck, cv = 128, 128, 256
    g = torch.Generator(device=DEV).manual_seed(11)
    lengths = [50, 300, 7]
    T = sum(lengths)
    x = (torch.randn(T, cq + ck + cv, generator=g, device=DEV) * 2).to(BF)
    ws = tuple((torch.randn(c, 4, generator=g, device=DEV) * 0.5).to(BF) for c in (cq, ck, cv))
    st = (torch.randn(3, cq + ck + cv, 3, generator=g, device=DEV) * 2).to(BF)
    cu = _cu(lengths)
    y, fin = kda_short_conv_fused(x, ws, cu, st)
    off = 0
    for w, c in zip(ws, (cq, ck, cv), strict=True):
        sl = slice(off, off + c)
        ys, fs = kda_short_conv(x[:, sl].contiguous(), w, cu, st[:, sl].contiguous())
        assert _same(y[:, sl], ys) and _same(fin[:, sl], fs)
        off += c


def test_accuracy_against_fp64():
    x, w, cu, st, _ = _data([200, 33], state=True, seed=12)
    y, _ = kda_short_conv(x, w, cu, st)
    ref = torch.nn.functional.silu(_fp64_acc(x, w, cu, st))
    assert (y.double() - ref).abs().max() < 0.05  # one BF16 rounding of values up to ~10


def _fp64_acc(x, w, cu, st):
    out = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    K = w.shape[1]
    for s in range(len(cu) - 1):
        a, b = int(cu[s]), int(cu[s + 1])
        raw = torch.cat([st[s].transpose(0, 1), x[a:b]]).double()
        acc = sum(w[:, k].double() * raw[k : k + b - a] for k in range(K))
        out[a:b] = acc
    return out


def test_real_layer0_weights():
    safetensors = pytest.importorskip("safetensors")
    if not os.path.exists(LAYER0):
        pytest.fail(f"real K3.1 layer-0 weights not found at {LAYER0}")
    from safetensors import safe_open

    ws = {}
    with safe_open(LAYER0, "pt", device="cpu") as f:
        for name in ("q", "k", "v"):
            key = f"language_model.model.layers.0.self_attn.{name}_conv1d.weight"
            ws[name] = conv_weight_from_checkpoint(f.get_tensor(key)).to(DEV)
    assert safetensors is not None
    C = ws["q"].shape[0]
    assert C == 96 * 128 and ws["q"].shape[1] == 4
    lengths = [37, 270, 1]
    g = torch.Generator(device=DEV).manual_seed(13)
    cu = _cu(lengths)
    for dtype in (torch.float32, BF):
        for name in ("q", "k", "v"):
            w = ws[name].to(dtype).contiguous()
            x = (torch.randn(sum(lengths), C, generator=g, device=DEV) * 2).to(BF)
            st = (torch.randn(3, C, 3, generator=g, device=DEV) * 2).to(BF)
            dy = torch.randn(sum(lengths), C, generator=g, device=DEV).to(BF)
            xg, wg = x.clone().requires_grad_(), w.clone().requires_grad_()
            y, fin = kda_short_conv(xg, wg, cu, st)
            y.backward(dy)
            ry, rf = short_conv_reference(x, w, cu, st)
            rdx, rdw = short_conv_bwd_reference(x, w, cu, dy, st)
            assert _same(y, ry) and _same(fin, rf)
            assert _same(xg.grad, rdx) and _same(wg.grad, rdw), f"{name} {dtype}"
    # fused q|k|v over the real weights
    xcat = (torch.randn(sum(lengths), 3 * C, generator=g, device=DEV) * 2).to(BF)
    wq = tuple(ws[n].to(BF).contiguous() for n in ("q", "k", "v"))
    yf, _ = kda_short_conv_fused(xcat, wq, cu)
    ry, _ = short_conv_reference(xcat, torch.cat(wq), cu)
    assert _same(yf, ry)


def test_fail_closed():
    x, w, cu, st, _ = _data([10, 6], state=True)
    pool = st.clone()
    slots = torch.tensor([0, 1], dtype=torch.int64, device=DEV)
    xd = x[:2].contiguous()
    with pytest.raises(ValueError, match="BF16"):
        kda_short_conv(x.float(), w, cu)
    with pytest.raises(ValueError, match="contiguous"):
        kda_short_conv(x[::2], w, _cu([8]))
    with pytest.raises(ValueError, match="contiguous"):
        kda_short_conv(torch.randn(16, 512, device=DEV).to(BF)[:, ::2], w, cu)
    with pytest.raises(ValueError, match="multiple of 8"):
        kda_short_conv(x[:, :250].contiguous(), w[:250].contiguous(), cu)
    with pytest.raises(ValueError, match="CUDA"):
        kda_short_conv(x.cpu(), w, cu)
    with pytest.raises(ValueError, match="weight"):
        kda_short_conv(x, w[:128].contiguous(), cu)
    with pytest.raises(ValueError, match="BF16 or FP32"):
        kda_short_conv(x, w.half(), cu)
    with pytest.raises(ValueError, match="kernel size"):
        kda_short_conv(x, torch.zeros(256, 9, device=DEV, dtype=BF), cu)
    with pytest.raises(ValueError, match="kernel size"):
        kda_short_conv(x, torch.zeros(256, 1, device=DEV, dtype=BF), cu)
    with pytest.raises(ValueError, match="cu_seqlens"):
        kda_short_conv(x, w, _cu([10, 5]))
    with pytest.raises(ValueError, match="cu_seqlens"):
        kda_short_conv(x, w, torch.tensor([0, 12, 10, 16], dtype=torch.int32))
    with pytest.raises(ValueError, match="cu_seqlens"):
        kda_short_conv(x, w, torch.tensor([1, 16], dtype=torch.int32))
    with pytest.raises(ValueError, match="cu_seqlens"):
        kda_short_conv(x, w, cu.float())
    with pytest.raises(ValueError, match="initial_state"):
        kda_short_conv(x, w, cu, st[:1].contiguous())
    with pytest.raises(ValueError, match="initial_state"):
        kda_short_conv(x, w, cu, st.float())
    with pytest.raises(ValueError, match="initial_state"):
        kda_short_conv(x, w, cu, st[:, :, :2].contiguous())
    with pytest.raises(ValueError, match="unique"):
        kda_short_conv_decode_(xd, w, pool, torch.tensor([1, 1], dtype=torch.int64, device=DEV))
    with pytest.raises(ValueError, match="range"):
        kda_short_conv_decode_(xd, w, pool, torch.tensor([0, 2], dtype=torch.int64, device=DEV))
    with pytest.raises(ValueError, match="range"):
        kda_short_conv_decode_(xd, w, pool, torch.tensor([-1, 0], dtype=torch.int64, device=DEV))
    with pytest.raises(ValueError, match="slots"):
        kda_short_conv_decode_(xd, w, pool, slots.int())
    with pytest.raises(ValueError, match="slots"):
        kda_short_conv_decode_(xd, w, pool, slots[:1].contiguous())
    with pytest.raises(ValueError, match="state_pool"):
        kda_short_conv_decode_(xd, w, pool.float(), slots)
    with pytest.raises(ValueError, match="state_pool"):
        kda_short_conv_decode_(xd, w, pool[:, :, :2].contiguous(), slots)
    with pytest.raises(ValueError, match="weights"):
        kda_short_conv_fused(x, (w, w), cu)
    with pytest.raises(ValueError, match="Cq"):
        kda_short_conv_fused(x, (w, w, w), cu)
    with pytest.raises(ValueError, match="checkpoint"):
        conv_weight_from_checkpoint(w)
    assert _same(pool, st)  # failed calls left the pool untouched


def test_empty_fused_projection():
    x = torch.zeros(2, 16, device=DEV, dtype=BF)
    weights = tuple(torch.ones(c, 4, device=DEV, dtype=BF) for c in (8, 0, 8))
    with pytest.raises(ValueError, match="positive multiple"):
        kda_short_conv_fused(x, weights, _cu([2]))
