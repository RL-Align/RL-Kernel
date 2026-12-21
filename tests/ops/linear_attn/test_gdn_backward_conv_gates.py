# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 row 21 (part 1): deterministic backward of the GDN conv, gates and Q/K L2 norm.

Held to FP64 autograd within a declared bound, bitwise reproducible run to run, and per-sequence
gradients (dx, dstate, da, db, dq / dk) bitwise invariant to packing, slot and split position.
Lines starting with ``[`` are report-only (run with ``-s``).
"""

import pytest
import torch

from rl_engine.backends.cuda.linear_attn.backward import (
    gdn_conv_backward_cuda,
    gdn_gates_l2norm_backward_cuda,
)
from rl_engine.backends.extension import _C, _EXT_AVAILABLE

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
if not (_EXT_AVAILABLE and hasattr(_C, "gdn_conv_backward")):  # pragma: no cover
    pytestmark = pytest.mark.skip(reason="extension built without the GDN backward kernels")

DEV = "cuda"
CH, W = 10240, 4
H, HV, K = 16, 48, 128
WIDTH = 2 * H * K + HV * K
SCALE = K**-0.5


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return torch.equal(_bits(a), _bits(b))


def _cu(*lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)


def _rel(got, want):
    got, want = got.double().cpu(), want.double().cpu()
    return float((got - want).abs().max() / want.abs().max().clamp_min(1e-30))


# --- conv ---------------------------------------------------------------------------


def _conv_inputs(lengths, slots, dtype, seed=0, bank=8):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(sum(lengths), CH, generator=g) * 2).to(dtype)
    weight = (torch.randn(CH, W, generator=g) * 0.5).to(dtype)
    bias = (torch.randn(CH, generator=g) * 0.1).to(dtype)
    state = (torch.randn(bank, CH, W - 1, generator=g) * 2).to(dtype)
    dout = torch.randn(sum(lengths), CH, generator=g).to(dtype)
    dnew = torch.randn(bank, CH, W - 1, generator=g).to(dtype)
    t = lambda v: v.to(DEV)  # noqa: E731
    return (
        t(x),
        t(weight),
        t(bias),
        t(state),
        _cu(*lengths),
        t(torch.tensor(slots)),
        t(dout),
        t(dnew),
    )


def _conv_fp64(x, weight, bias, state, cu, slots, dout, dnew, activation="silu"):
    leaves = [t.detach().double().requires_grad_(True) for t in (x, weight, bias, state)]
    x6, w6, b6, s6 = leaves
    tail = W - 1
    outs = []
    new_state = s6.clone()
    bounds = cu.tolist()
    for n, slot in enumerate(slots.tolist()):
        seg = x6[bounds[n] : bounds[n + 1]]
        stream = torch.cat([s6[slot].t(), seg], dim=0)  # [tail + L, C]
        length = seg.shape[0]
        if length:
            acc = b6.expand(length, CH).clone()
            for k in range(W):
                acc = acc + stream[k : k + length] * w6[:, k]
            outs.append(torch.nn.functional.silu(acc) if activation else acc)
            idx = torch.tensor([slot], device=DEV)
            new_state = new_state.index_copy(0, idx, stream[length : length + tail].t()[None])
    out = torch.cat(outs) if outs else x6.sum() * 0
    grads = torch.autograd.grad(
        [out, new_state], leaves, [dout.double(), dnew.double()], allow_unused=True
    )
    return grads  # dx, dw, db, dstate


@pytest.mark.parametrize(("dtype", "bound"), [(torch.float32, 2e-5), (torch.bfloat16, 5e-2)])
def test_conv_backward_matches_fp64_autograd(dtype, bound):
    args = _conv_inputs([0, 1, 2, 3, 4, 37, 90], [3, 0, 5, 7, 1, 6, 2], dtype)
    x, weight, bias, state, cu, slots, dout, dnew = args
    dx, dw, db, dstate = gdn_conv_backward_cuda(
        x, weight, state, cu, slots, dout, bias=bias, dnew_state=dnew
    )
    want = _conv_fp64(*args)
    errs = {
        n: _rel(g, w) for n, g, w in zip(("dx", "dw", "db", "dstate"), (dx, dw, db, dstate), want)
    }
    print(f"[conv-bwd-vs-fp64] {dtype} " + " ".join(f"{k}={v:.2e}" for k, v in errs.items()))
    assert all(v < bound for v in errs.values()), errs


def test_conv_backward_is_reproducible_and_per_sequence_invariant():
    lengths, slots = [40, 7, 90], [2, 5, 0]
    args = _conv_inputs(lengths, slots, torch.bfloat16)
    x, weight, bias, state, cu, slot_t, dout, dnew = args
    first = gdn_conv_backward_cuda(x, weight, state, cu, slot_t, dout, bias=bias, dnew_state=dnew)
    for _ in range(3):
        again = gdn_conv_backward_cuda(
            x, weight, state, cu, slot_t, dout, bias=bias, dnew_state=dnew
        )
        assert all(_same(a, b) for a, b in zip(first, again))
    dx, _, _, dstate = first
    bounds = cu.tolist()
    for i, n in enumerate(lengths):
        lo, hi = bounds[i], bounds[i + 1]
        for slot in (slots[i], 6):
            st, dn = state.clone(), dnew.clone()
            st[slot], dn[slot] = state[slots[i]], dnew[slots[i]]
            dxi, _, _, dsi = gdn_conv_backward_cuda(
                x[lo:hi].contiguous(), weight, st, _cu(n), torch.tensor([slot], device=DEV),
                dout[lo:hi].contiguous(), bias=bias, dnew_state=dn,
            )  # fmt: skip
            assert _same(dxi, dx[lo:hi])
            assert _same(dsi[slot], dstate[slots[i]])
    # slots the call did not touch pass the new-state gradient through
    for slot in (1, 3, 4, 6, 7):
        assert _same(dstate[slot], dnew[slot])


def test_conv_backward_split_chain_matches_one_call():
    """dx of a split sequence matches the unsplit dx when the state gradient is chained."""
    length, cut = 120, 47
    args = _conv_inputs([length], [3], torch.float32)
    x, weight, bias, state, cu, slots, dout, dnew = args
    from rl_engine.backends.cuda.linear_attn.causal_conv1d import causal_conv1d_packed_cuda

    dx_full, dw_full, _, ds_full = gdn_conv_backward_cuda(
        x, weight, state, cu, slots, dout, bias=bias, dnew_state=dnew
    )
    _, mid = causal_conv1d_packed_cuda(
        x[:cut].contiguous(), weight, state, _cu(cut), slots, bias=bias
    )
    dx2, dw2, _, dmid = gdn_conv_backward_cuda(
        x[cut:].contiguous(), weight, mid, _cu(length - cut), slots, dout[cut:].contiguous(),
        bias=bias, dnew_state=dnew,
    )  # fmt: skip
    dx1, dw1, _, ds1 = gdn_conv_backward_cuda(
        x[:cut].contiguous(), weight, state, _cu(cut), slots, dout[:cut].contiguous(),
        bias=bias, dnew_state=dmid,
    )  # fmt: skip
    # the chained sums associate differently from the unsplit ones: FP32 round-off, not bits
    assert _rel(torch.cat([dx1, dx2]), dx_full) < 1e-5
    assert _rel(ds1, ds_full) < 1e-5
    print(f"[conv-bwd-split-dw] max_rel(dw1+dw2 vs dw)={_rel(dw1 + dw2, dw_full):.2e}")


# --- gates and L2 norm -----------------------------------------------------------------


def _gate_inputs(tokens, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    qkv = (torch.randn(tokens, WIDTH, generator=g) * 3).to(dtype)
    a = (torch.randn(tokens, HV, generator=g) * 3).to(dtype)
    b = (torch.randn(tokens, HV, generator=g) * 3).to(dtype)
    A_log = (torch.randn(HV, generator=g) * 0.5).float()
    dt = (torch.randn(HV, generator=g) * 2).float()
    dq = torch.randn(tokens, H, K, generator=g)
    dk = torch.randn(tokens, H, K, generator=g)
    dg = torch.randn(tokens, HV, generator=g)
    dbeta = torch.randn(tokens, HV, generator=g)
    return tuple(t.to(DEV) for t in (qkv, a, b, A_log, dt, dq, dk, dg, dbeta))


def _gates_fp64(qkv, a, b, A_log, dt, dq, dk, dg, dbeta, normalize=True):
    leaves = [t.detach().double().requires_grad_(True) for t in (qkv, a, b, A_log, dt)]
    q6, a6, b6, A6, d6 = leaves
    t = q6.shape[0]
    q = q6[:, : H * K].reshape(t, H, K)
    k = q6[:, H * K : 2 * H * K].reshape(t, H, K)
    if normalize:
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q * SCALE
    xs = a6 + d6
    sp = torch.where(xs > 20, xs, torch.log1p(torch.exp(torch.clamp(xs, max=20))))
    g = -torch.exp(A6) * sp
    beta = torch.sigmoid(b6)
    return torch.autograd.grad(
        [q, k, g, beta], leaves, [dq.double(), dk.double(), dg.double(), dbeta.double()]
    )


@pytest.mark.parametrize(("dtype", "bound"), [(torch.float32, 2e-5), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("normalize", [True, False])
def test_gates_l2norm_backward_matches_fp64_autograd(dtype, bound, normalize):
    args = _gate_inputs(130, dtype)
    got = gdn_gates_l2norm_backward_cuda(
        *args, num_k_heads=H, head_dim=K, scale=SCALE, use_qk_l2norm=normalize
    )
    dqkv, da, db, dA, ddt = got
    want = _gates_fp64(*args, normalize=normalize)
    # the v segment of dqkv belongs to the recurrence backward and is zero here
    assert float(dqkv[:, 2 * H * K :].abs().max()) == 0.0
    errs = {
        "dqk": _rel(dqkv[:, : 2 * H * K], want[0][:, : 2 * H * K]),
        "da": _rel(da, want[1]),
        "db": _rel(db, want[2]),
        "dA_log": _rel(dA, want[3]),
        "ddt_bias": _rel(ddt, want[4]),
    }
    print(
        f"[gates-bwd-vs-fp64] {dtype} norm={normalize} "
        + " ".join(f"{k}={v:.2e}" for k, v in errs.items())
    )
    assert all(v < bound for v in errs.values()), errs


def test_gates_backward_is_reproducible_and_row_invariant():
    args = _gate_inputs(150, torch.bfloat16)
    kwargs = {"num_k_heads": H, "head_dim": K, "scale": SCALE}
    full = gdn_gates_l2norm_backward_cuda(*args, **kwargs)
    again = gdn_gates_l2norm_backward_cuda(*args, **kwargs)
    assert all(_same(a, b) for a, b in zip(full, again))
    qkv, a, b, A, dt, dq, dk, dg, dbeta = args
    for lo, hi in ((0, 1), (7, 8), (149, 150), (3, 90)):
        part = gdn_gates_l2norm_backward_cuda(
            qkv[lo:hi].contiguous(), a[lo:hi].contiguous(), b[lo:hi].contiguous(), A, dt,
            dq[lo:hi].contiguous(), dk[lo:hi].contiguous(), dg[lo:hi].contiguous(),
            dbeta[lo:hi].contiguous(), **kwargs,
        )  # fmt: skip
        # per-token gradients are row-invariant; dA_log / ddt_bias fold over the tokens of the call
        assert all(_same(p, f[lo:hi]) for p, f in zip(part[:3], full[:3])), (lo, hi)


def test_backward_rejects_host_tensors_and_honours_a_strided_bias():
    x, weight, bias, state, cu, slots, dout, dnew = _conv_inputs([5, 9], [1, 2], torch.bfloat16)
    conv = lambda **kw: gdn_conv_backward_cuda(  # noqa: E731
        x, weight, state, cu, slots, kw.pop("dout", dout), **{"bias": bias, **kw}
    )
    want = conv()
    got = conv(bias=torch.stack([bias, -bias], dim=1)[:, 0])
    assert all(_same(a, b) for a, b in zip(got, want, strict=True))
    for kwargs in ({"bias": bias.cpu()}, {"dout": dout.cpu()}, {"dnew_state": dnew.cpu()}):
        with pytest.raises(ValueError):
            conv(**kwargs)
    with pytest.raises(RuntimeError, match="expected x"):  # the binding checks shapes itself
        _C.gdn_conv_backward(
            x, weight[:-1].contiguous(), None, state, cu.to(DEV), slots, dout, None, True
        )
    args = _gate_inputs(4, torch.bfloat16)
    with pytest.raises(ValueError, match="dq"):
        gdn_gates_l2norm_backward_cuda(
            *args[:5], args[5].cpu(), *args[6:], num_k_heads=H, head_dim=K, scale=SCALE
        )


def test_backward_bindings_reject_float64_and_wrappers_reject_host_tensors():
    x, weight, bias, state, cu, slots, dout, dnew = _conv_inputs([5, 9], [1, 2], torch.bfloat16)
    with pytest.raises(RuntimeError, match="FP32, BF16 or FP16"):
        _C.gdn_conv_backward(
            x.double(), weight.double(), None, state.double(), cu.to(DEV), slots, dout.double(),
            None, True,
        )  # fmt: skip
    with pytest.raises(ValueError, match="CUDA"):
        gdn_conv_backward_cuda(x.cpu(), weight.cpu(), state.cpu(), cu, slots.cpu(), dout.cpu())
    qkv, a, b, A_log, dt_bias, dq, dk, dg, dbeta = _gate_inputs(4, torch.float32)
    with pytest.raises(RuntimeError, match="FP32, BF16 or FP16"):
        _C.gdn_gates_l2norm_backward(
            qkv.double(), a.double(), b.double(), A_log.double(), dt_bias.double(),
            dq, dk, dg, dbeta, H, K, SCALE, True,
        )  # fmt: skip
    with pytest.raises(ValueError, match="CUDA"):
        gdn_gates_l2norm_backward_cuda(
            *(t.cpu() for t in (qkv, a, b, A_log, dt_bias, dq, dk, dg, dbeta)),
            num_k_heads=H, head_dim=K, scale=SCALE,
        )  # fmt: skip
